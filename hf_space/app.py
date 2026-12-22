"""Hugging Face Spaces chess web demo supporting dynamic .onnx and .pt checkpoints."""

from __future__ import annotations

from collections import OrderedDict
import importlib.util
import os
from pathlib import Path
import threading
import time
from typing import Any

import chess
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
import uvicorn

from chessnet.encoding.planes import VersionType, encode_board
from chessnet.encoding.policy_map import encode_move, legal_move_mask

ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"
CHECKPOINTS_DIR = Path(os.environ.get("CHESS_CHECKPOINTS_DIR", str(ROOT / "checkpoints"))).resolve()
NUM_THREADS = int(os.environ.get("CHESS_NUM_THREADS", "2"))
MAX_CACHED_MODELS = int(os.environ.get("CHESS_MAX_CACHED_MODELS", "4"))

_HAS_ORT = importlib.util.find_spec("onnxruntime") is not None
_HAS_TORCH = importlib.util.find_spec("torch") is not None

_PLANES_TO_VERSION: dict[int, VersionType] = {
    38: "v1",
    51: "v2",
    52: "fx52",
    112: "lc0",
}


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class OnnxPredictor:
    """ONNX Runtime CPU predictor for ChessNet (.onnx)."""

    def __init__(self, onnx_path: Path, num_threads: int = 2) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name: str = inp.name
        in_channels = int(inp.shape[1])
        if in_channels not in _PLANES_TO_VERSION:
            raise ValueError(f"Unsupported ONNX input channels: {in_channels}")
        self.version: VersionType = _PLANES_TO_VERSION[in_channels]
        self.head: str = "wdlp" if len(self.session.get_outputs()) >= 3 else "mse"

    def _forward(self, board: chess.Board) -> list[np.ndarray]:
        features = encode_board(board, version=self.version, dtype=np.float32)
        x = np.expand_dims(features, axis=0)
        return self.session.run(None, {self.input_name: x})

    def predict(self, board: chess.Board) -> tuple[np.ndarray, float]:
        outputs = self._forward(board)
        logits = outputs[0][0].astype(np.float32, copy=False)
        legal = legal_move_mask(board)
        if not bool(legal.any()):
            raise ValueError("Cannot predict a board with no legal moves")
        masked = np.where(legal, logits, -np.inf)
        probabilities = _softmax_1d(masked)
        if self.head == "wdlp":
            probs = _softmax_1d(outputs[1][0].astype(np.float32, copy=False))
            val = float(probs[2] - probs[0])
        else:
            val = float(outputs[1][0])
        return probabilities, val

    def evaluate(self, board: chess.Board) -> dict[str, Any] | None:
        if board.is_game_over(claim_draw=True):
            return None
        outputs = self._forward(board)
        if self.head == "wdlp":
            probs = _softmax_1d(outputs[1][0].astype(np.float32, copy=False)).tolist()
            if board.turn == chess.WHITE:
                white_win, draw, black_win = probs[2], probs[1], probs[0]
            else:
                white_win, draw, black_win = probs[0], probs[1], probs[2]
            plies_left = max(0.0, float(outputs[2][0]) * 100.0)
            return {
                "white": round(white_win, 4),
                "draw": round(draw, 4),
                "black": round(black_win, 4),
                "plies_left": round(plies_left, 1),
                "moves_left": round(plies_left / 2.0, 1),
            }
        val = float(outputs[1][0])
        white_val = val if board.turn == chess.WHITE else -val
        return {
            "white": None,
            "draw": None,
            "black": None,
            "value": round(white_val, 4),
            "plies_left": None,
            "moves_left": None,
        }


class TorchPredictor:
    """PyTorch CPU predictor for ChessNet (.pt)."""

    def __init__(self, pt_path: Path, num_threads: int = 2) -> None:
        import torch
        from chessnet.models import ChessNet, NeuralPredictor, WDLPOutput, scalar_value

        torch.set_num_threads(num_threads)
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.model_config: dict[str, Any] = dict(payload["model_config"])
        model = ChessNet(**self.model_config)
        model.load_state_dict(payload["model_state_dict"])
        self._torch = torch
        self._WDLPOutput = WDLPOutput
        self._scalar_value = scalar_value
        self._predictor = NeuralPredictor(model)
        self.version: VersionType = model.version
        self.head: str = model.head

    def predict(self, board: chess.Board) -> tuple[np.ndarray, float]:
        return self._predictor.predict(board)

    def evaluate(self, board: chess.Board) -> dict[str, Any] | None:
        if board.is_game_over(claim_draw=True):
            return None
        with self._torch.inference_mode():
            features = encode_board(board, version=self.version, dtype=np.float32)
            x = self._torch.from_numpy(features).unsqueeze(0)
            _, value_output = self._predictor.model(x)
            if isinstance(value_output, self._WDLPOutput):
                probs = value_output.wdl_logits[0].float().softmax(dim=0).cpu().tolist()
                if board.turn == chess.WHITE:
                    white_win, draw, black_win = probs[2], probs[1], probs[0]
                else:
                    white_win, draw, black_win = probs[0], probs[1], probs[2]
                plies_left = max(0.0, float(value_output.plies_left[0].item()) * 100.0)
                return {
                    "white": round(white_win, 4),
                    "draw": round(draw, 4),
                    "black": round(black_win, 4),
                    "plies_left": round(plies_left, 1),
                    "moves_left": round(plies_left / 2.0, 1),
                }
            val = float(self._scalar_value(value_output)[0].item())
            white_val = val if board.turn == chess.WHITE else -val
            return {
                "white": None,
                "draw": None,
                "black": None,
                "value": round(white_val, 4),
                "plies_left": None,
                "moves_left": None,
            }


class CheckpointManager:
    """Scans `checkpoints/` dynamically and caches loaded predictors with LRU eviction."""

    def __init__(self, base_dir: Path, num_threads: int = 2, max_cached: int = 4) -> None:
        self.base_dir = base_dir
        self.num_threads = num_threads
        self.max_cached = max(1, max_cached)
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[float, Any, dict[str, Any]]] = OrderedDict()

    def list_checkpoints(self) -> list[dict[str, Any]]:
        if not self.base_dir.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for path in sorted(self.base_dir.rglob("*")):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext not in (".onnx", ".pt"):
                continue
            rel = path.relative_to(self.base_dir).as_posix()
            available = _HAS_ORT if ext == ".onnx" else _HAS_TORCH
            entries.append(
                {
                    "id": rel,
                    "name": rel,
                    "ext": ext,
                    "backend": "onnxruntime" if ext == ".onnx" else "pytorch",
                    "size_mb": round(path.stat().st_size / 1e6, 2),
                    "available": available,
                }
            )
        # Prefer ONNX models first, then alphabetically
        entries.sort(key=lambda e: (0 if e["ext"] == ".onnx" else 1, e["id"].lower()))
        return entries

    def _resolve(self, checkpoint_id: str) -> Path:
        if not checkpoint_id or Path(checkpoint_id).is_absolute():
            raise ValueError("Invalid checkpoint path.")
        candidate = (self.base_dir / checkpoint_id).resolve()
        try:
            candidate.relative_to(self.base_dir)
        except ValueError as exc:
            raise ValueError("Checkpoint path escapes checkpoints directory.") from exc
        if not candidate.is_file() or candidate.suffix.lower() not in (".onnx", ".pt"):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_id}")
        return candidate

    def get(self, checkpoint_id: str | None) -> tuple[Any, dict[str, Any]]:
        if not checkpoint_id:
            avail = [c for c in self.list_checkpoints() if c["available"]]
            if not avail:
                raise FileNotFoundError("Không tìm thấy checkpoint (.onnx / .pt) nào trong thư mục checkpoints/.")
            checkpoint_id = avail[0]["id"]

        path = self._resolve(checkpoint_id)
        mtime = path.stat().st_mtime

        with self._lock:
            cached = self._cache.get(checkpoint_id)
            if cached is not None and cached[0] == mtime:
                self._cache.move_to_end(checkpoint_id)
                return cached[1], cached[2]

        ext = path.suffix.lower()
        if ext == ".onnx":
            if not _HAS_ORT:
                raise RuntimeError("onnxruntime chưa được cài đặt.")
            predictor: Any = OnnxPredictor(path, num_threads=self.num_threads)
            meta = {
                "id": checkpoint_id,
                "checkpoint": path.name,
                "version": predictor.version,
                "head": predictor.head,
                "kernel": "onnx",
                "backend": "onnxruntime",
                "size_mb": round(path.stat().st_size / 1e6, 2),
            }
        else:
            if not _HAS_TORCH:
                raise RuntimeError("PyTorch chưa được cài đặt để nạp checkpoint .pt.")
            predictor = TorchPredictor(path, num_threads=self.num_threads)
            meta = {
                "id": checkpoint_id,
                "checkpoint": path.name,
                "backend": "pytorch",
                "size_mb": round(path.stat().st_size / 1e6, 2),
                **predictor.model_config,
            }

        with self._lock:
            self._cache[checkpoint_id] = (mtime, predictor, meta)
            self._cache.move_to_end(checkpoint_id)
            while len(self._cache) > self.max_cached:
                self._cache.popitem(last=False)

        return predictor, meta


def play_turn(body: dict[str, Any], manager: CheckpointManager) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object.")
    history = body.get("moves", [])
    color = body.get("color", "white")
    checkpoint_id = body.get("checkpoint")
    if color not in ("white", "black") or not isinstance(history, list):
        raise ValueError("Invalid color or move history.")

    predictor, model_meta = manager.get(checkpoint_id)

    human = color == "white"
    board = chess.Board()
    san: list[str] = []
    for uci in history:
        if not isinstance(uci, str) or board.is_game_over(claim_draw=True):
            raise ValueError("Invalid move history.")
        move = board.parse_uci(uci)
        if not move:
            raise ValueError("Null moves are unavailable.")
        san.append(board.san(move))
        board.push(move)

    reply = None
    infer_ms = None
    t0 = time.perf_counter()
    if board.turn != human and not board.is_game_over(claim_draw=True):
        probabilities, _ = predictor.predict(board)
        move = max(
            board.legal_moves,
            key=lambda candidate: probabilities[encode_move(candidate, board.turn)],
        )
        reply = move.uci()
        san.append(board.san(move))
        board.push(move)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    outcome = board.outcome(claim_draw=True)
    evaluation = predictor.evaluate(board) if outcome is None else None
    return {
        "moves": [move.uci() for move in board.move_stack],
        "san": san,
        "pieces": {chess.square_name(sq): piece.symbol() for sq, piece in board.piece_map().items()},
        "legal": [move.uci() for move in board.legal_moves] if outcome is None else [],
        "reply": reply,
        "check": chess.square_name(board.king(board.turn)) if board.is_check() else None,
        "result": outcome.result() if outcome else None,
        "ending": outcome.termination.name.lower() if outcome else None,
        "eval": evaluation,
        "inference_ms": infer_ms,
        "model": model_meta,
    }


manager = CheckpointManager(CHECKPOINTS_DIR, num_threads=NUM_THREADS, max_cached=MAX_CACHED_MODELS)
app = FastAPI(title="ChessNet Play Demo")


@app.get("/")
def index():
    return FileResponse(UI_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/app.js")
def app_script():
    return FileResponse(UI_DIR / "app.js", media_type="application/javascript", headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    return {"status": "ok", "checkpoints": len(manager.list_checkpoints())}


@app.get("/checkpoints")
def list_checkpoints():
    items = manager.list_checkpoints()
    return {"checkpoints": items, "dir": CHECKPOINTS_DIR.name}


@app.get("/model")
def model_info(checkpoint: str | None = Query(default=None)):
    try:
        _, meta = manager.get(checkpoint)
        return meta
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/turn")
async def turn(body: dict[str, Any]):
    try:
        return play_turn(body, manager)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
