"""Hugging Face ZeroGPU + Gradio chess web demo supporting dynamic .pt (GPU) and .onnx (CPU) checkpoints."""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_SSR_MODE", "false")

# `spaces` MUST be imported before `torch` on Hugging Face ZeroGPU.
try:
    import spaces  # type: ignore[import-not-found]
    _HAS_SPACES = True
except ImportError:  # Local Windows/Linux fallback without ZeroGPU
    _HAS_SPACES = False

    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            if fn is not None:
                return fn
            return lambda f: f

    spaces = _SpacesFallback()  # type: ignore[assignment]

from collections import OrderedDict
import importlib.util
from pathlib import Path
import threading
import time
from typing import Any

import chess
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
import gradio as gr
import numpy as np
import torch
import uvicorn

from chessnet.encoding.planes import VersionType, encode_board
from chessnet.encoding.policy_map import encode_move, legal_move_mask
from chessnet.models import ChessNet, WDLPOutput, scalar_value
from mcts import MCTSConfig, run_batched_mcts

ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"
CHECKPOINTS_DIR = Path(os.environ.get("CHESS_CHECKPOINTS_DIR", str(ROOT / "checkpoints"))).resolve()
NUM_THREADS = int(os.environ.get("CHESS_NUM_THREADS", "2"))
MAX_CACHED_MODELS = int(os.environ.get("CHESS_MAX_CACHED_MODELS", "4"))

_HAS_ORT = importlib.util.find_spec("onnxruntime") is not None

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

    def eval_batch(self, batch_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run a single batched ONNX Runtime forward pass returning `(logits, scalar_values)`."""
        x = np.ascontiguousarray(batch_features, dtype=np.float32)
        outputs = self.session.run(None, {self.input_name: x})
        logits = outputs[0].astype(np.float32, copy=False)
        if self.head == "wdlp":
            wdl = outputs[1].astype(np.float32, copy=False)
            shifted = wdl - np.max(wdl, axis=-1, keepdims=True)
            exps = np.exp(shifted)
            probs = exps / np.sum(exps, axis=-1, keepdims=True)
            values = (probs[:, 2] - probs[:, 0]).astype(np.float32, copy=False)
        else:
            values = outputs[1].astype(np.float32, copy=False).reshape(-1)
        return logits, values

    def search_mcts(self, board: chess.Board, mcts_cfg: MCTSConfig) -> tuple[chess.Move, dict[str, Any]]:
        return run_batched_mcts(board, self.version, self.eval_batch, mcts_cfg)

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


# Keep loaded PyTorch CPU models in a module-level cache so @spaces.GPU can move them to CUDA on demand.
_TORCH_MODELS_LOCK = threading.Lock()
_TORCH_MODELS: OrderedDict[str, tuple[float, ChessNet, dict[str, Any]]] = OrderedDict()


def _load_torch_model_cpu(pt_path: Path, checkpoint_id: str) -> tuple[ChessNet, dict[str, Any]]:
    mtime = pt_path.stat().st_mtime
    with _TORCH_MODELS_LOCK:
        cached = _TORCH_MODELS.get(checkpoint_id)
        if cached is not None and cached[0] == mtime:
            _TORCH_MODELS.move_to_end(checkpoint_id)
            return cached[1], cached[2]

    torch.set_num_threads(NUM_THREADS)
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    model_cfg = dict(payload["model_config"])
    model = ChessNet(**model_cfg).eval()
    model.load_state_dict(payload["model_state_dict"])

    with _TORCH_MODELS_LOCK:
        _TORCH_MODELS[checkpoint_id] = (mtime, model, model_cfg)
        _TORCH_MODELS.move_to_end(checkpoint_id)
        while len(_TORCH_MODELS) > MAX_CACHED_MODELS:
            _TORCH_MODELS.popitem(last=False)
    return model, model_cfg


def _run_torch_forward_impl(
    pt_path_str: str,
    checkpoint_id: str,
    features_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    """Run PyTorch ChessNet forward pass on CUDA if available (otherwise CPU)."""
    model, _ = _load_torch_model_cpu(Path(pt_path_str), checkpoint_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dev = model.to(device)
    x = torch.from_numpy(features_np).unsqueeze(0).to(device=device, dtype=torch.float32)

    with torch.inference_mode():
        if device.type == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                policy_logits, value_output = model_dev(x)
        else:
            policy_logits, value_output = model_dev(x)

    pol_np = policy_logits[0].detach().float().cpu().numpy()
    if isinstance(value_output, WDLPOutput):
        wdl_np = value_output.wdl_logits[0].detach().float().cpu().numpy()
        ply_np = value_output.plies_left[0].detach().float().cpu().numpy()
        return pol_np, wdl_np, ply_np, device.type
    val_np = scalar_value(value_output)[0].detach().float().cpu().numpy()
    return pol_np, val_np, None, device.type


def _run_torch_batch_impl(
    pt_path_str: str,
    checkpoint_id: str,
    batch_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched PyTorch forward pass on CUDA if available (otherwise CPU)."""
    model, _ = _load_torch_model_cpu(Path(pt_path_str), checkpoint_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dev = model.to(device)
    x = torch.from_numpy(np.ascontiguousarray(batch_features, dtype=np.float32)).to(device=device)

    with torch.inference_mode():
        if device.type == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                policy_logits, value_output = model_dev(x)
        else:
            policy_logits, value_output = model_dev(x)

    pol_np = policy_logits.detach().float().cpu().numpy()
    val_np = scalar_value(value_output).detach().float().cpu().numpy().reshape(-1)
    return pol_np, val_np


@spaces.GPU(duration=30)
def run_torch_mcts_gpu(
    pt_path_str: str,
    checkpoint_id: str,
    version: VersionType,
    board_fen: str,
    move_ucis: list[str],
    mcts_params: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Run an entire Batched MCTS search inside a SINGLE ZeroGPU allocation."""
    board = chess.Board()
    for uci in move_ucis:
        board.push_uci(uci)
    if board.fen() != board_fen:
        board = chess.Board(board_fen)

    cfg = MCTSConfig(**mcts_params)
    best_move, stats = run_batched_mcts(
        board,
        version,
        lambda batch_x: _run_torch_batch_impl(pt_path_str, checkpoint_id, batch_x),
        cfg,
    )
    return best_move.uci(), stats


@spaces.GPU(duration=15)
def run_torch_gpu_forward(
    pt_path_str: str,
    checkpoint_id: str,
    features_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    """ZeroGPU entry point for FastAPI `/turn` requests using `.pt` checkpoints."""
    return _run_torch_forward_impl(pt_path_str, checkpoint_id, features_np)


class TorchGpuPredictor:
    """PyTorch predictor using `@spaces.GPU` for `.pt` checkpoints."""

    def __init__(self, pt_path: Path, checkpoint_id: str) -> None:
        self.pt_path = pt_path
        self.checkpoint_id = checkpoint_id
        model, model_cfg = _load_torch_model_cpu(pt_path, checkpoint_id)
        self.model_config = model_cfg
        self.version: VersionType = model.version
        self.head: str = model.head

    def _forward(
        self,
        board: chess.Board,
        in_gpu_context: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
        features = encode_board(board, version=self.version, dtype=np.float32)
        if in_gpu_context:
            return _run_torch_forward_impl(str(self.pt_path), self.checkpoint_id, features)
        return run_torch_gpu_forward(str(self.pt_path), self.checkpoint_id, features)

    def predict(self, board: chess.Board, in_gpu_context: bool = False) -> tuple[np.ndarray, float]:
        logits, wdl_or_val, _, _ = self._forward(board, in_gpu_context=in_gpu_context)
        legal = legal_move_mask(board)
        if not bool(legal.any()):
            raise ValueError("Cannot predict a board with no legal moves")
        masked = np.where(legal, logits, -np.inf)
        probabilities = _softmax_1d(masked)
        if self.head == "wdlp":
            probs = _softmax_1d(wdl_or_val)
            val = float(probs[2] - probs[0])
        else:
            val = float(wdl_or_val)
        return probabilities, val

    def evaluate(self, board: chess.Board, in_gpu_context: bool = False) -> dict[str, Any] | None:
        if board.is_game_over(claim_draw=True):
            return None
        _, wdl_or_val, ply_np, _ = self._forward(board, in_gpu_context=in_gpu_context)
        if self.head == "wdlp" and ply_np is not None:
            probs = _softmax_1d(wdl_or_val).tolist()
            if board.turn == chess.WHITE:
                white_win, draw, black_win = probs[2], probs[1], probs[0]
            else:
                white_win, draw, black_win = probs[0], probs[1], probs[2]
            plies_left = max(0.0, float(ply_np) * 100.0)
            return {
                "white": round(white_win, 4),
                "draw": round(draw, 4),
                "black": round(black_win, 4),
                "plies_left": round(plies_left, 1),
                "moves_left": round(plies_left / 2.0, 1),
            }
        val = float(wdl_or_val)
        white_val = val if board.turn == chess.WHITE else -val
        return {
            "white": None,
            "draw": None,
            "black": None,
            "value": round(white_val, 4),
            "plies_left": None,
            "moves_left": None,
        }

    def search_mcts(self, board: chess.Board, mcts_cfg: MCTSConfig) -> tuple[chess.Move, dict[str, Any]]:
        move_ucis = [m.uci() for m in board.move_stack]
        params = {
            "simulations": mcts_cfg.simulations,
            "batch_size": mcts_cfg.batch_size,
            "c_puct": mcts_cfg.c_puct,
            "fpu_reduction": mcts_cfg.fpu_reduction,
            "virtual_loss": mcts_cfg.virtual_loss,
        }
        best_uci, stats = run_torch_mcts_gpu(
            str(self.pt_path),
            self.checkpoint_id,
            self.version,
            board.fen(),
            move_ucis,
            params,
        )
        return chess.Move.from_uci(best_uci), stats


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
            available = _HAS_ORT if ext == ".onnx" else True
            entries.append(
                {
                    "id": rel,
                    "name": rel,
                    "ext": ext,
                    "backend": "onnxruntime-cpu" if ext == ".onnx" else ("pytorch-zerogpu" if _HAS_SPACES else "pytorch"),
                    "size_mb": round(path.stat().st_size / 1e6, 2),
                    "available": available,
                }
            )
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
                "backend": "onnxruntime-cpu",
                "size_mb": round(path.stat().st_size / 1e6, 2),
            }
        else:
            predictor = TorchGpuPredictor(path, checkpoint_id)
            meta = {
                "id": checkpoint_id,
                "checkpoint": path.name,
                "backend": "pytorch-zerogpu" if _HAS_SPACES else "pytorch",
                "size_mb": round(path.stat().st_size / 1e6, 2),
                **predictor.model_config,
            }

        with self._lock:
            self._cache[checkpoint_id] = (mtime, predictor, meta)
            self._cache.move_to_end(checkpoint_id)
            while len(self._cache) > self.max_cached:
                self._cache.popitem(last=False)

        return predictor, meta


def _parse_mcts_config(raw: Any) -> MCTSConfig:
    if not isinstance(raw, dict):
        raw = {}
    def _clamp_int(key: str, default: int, lo: int, hi: int) -> int:
        try:
            v = int(raw.get(key, default))
        except (TypeError, ValueError):
            v = default
        return max(lo, min(hi, v))

    def _clamp_float(key: str, default: float, lo: float, hi: float) -> float:
        try:
            v = float(raw.get(key, default))
        except (TypeError, ValueError):
            v = default
        return max(lo, min(hi, v))

    return MCTSConfig(
        simulations=_clamp_int("simulations", 100, 1, 2000),
        batch_size=_clamp_int("batch_size", 16, 1, 64),
        c_puct=_clamp_float("c_puct", 1.5, 0.1, 5.0),
        fpu_reduction=_clamp_float("fpu_reduction", 0.2, 0.0, 1.0),
        virtual_loss=_clamp_float("virtual_loss", 1.0, 0.0, 3.0),
    )


def play_turn(body: dict[str, Any], manager: CheckpointManager) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object.")
    history = body.get("moves", [])
    color = body.get("color", "white")
    checkpoint_id = body.get("checkpoint")
    mode = str(body.get("mode", "policy")).lower()
    if mode not in ("policy", "mcts"):
        raise ValueError("Invalid mode: expected 'policy' or 'mcts'.")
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
    mcts_stats: dict[str, Any] | None = None
    t0 = time.perf_counter()
    if board.turn != human and not board.is_game_over(claim_draw=True):
        if mode == "mcts":
            mcts_cfg = _parse_mcts_config(body.get("mcts"))
            move, mcts_stats = predictor.search_mcts(board, mcts_cfg)
        else:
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
        "mode": mode,
        "mcts": mcts_stats,
        "inference_ms": infer_ms,
        "model": model_meta,
    }


manager = CheckpointManager(CHECKPOINTS_DIR, num_threads=NUM_THREADS, max_cached=MAX_CACHED_MODELS)

# Gradio Blocks interface wired to the real @spaces.GPU PyTorch inference function (mounted at /gradio)
@spaces.GPU(duration=15)
def gradio_predict_fen(fen: str, checkpoint_id: str) -> str:
    """Analyze a FEN position using a `.pt` (ZeroGPU) or `.onnx` checkpoint."""
    board = chess.Board(fen.strip() or chess.STARTING_FEN)
    if board.is_game_over(claim_draw=True):
        return f"Game over: {board.outcome(claim_draw=True).result()}"
    predictor, meta = manager.get(checkpoint_id or None)
    t0 = time.perf_counter()
    if isinstance(predictor, TorchGpuPredictor):
        probs, _ = predictor.predict(board, in_gpu_context=True)
        ev = predictor.evaluate(board, in_gpu_context=True)
    else:
        probs, _ = predictor.predict(board)
        ev = predictor.evaluate(board)
    best_move = max(board.legal_moves, key=lambda m: probs[encode_move(m, board.turn)])
    ms = (time.perf_counter() - t0) * 1000.0
    if ev and ev.get("white") is not None:
        return (
            f"Model: {meta['id']} ({meta['backend']})\n"
            f"Best move: {board.san(best_move)} ({best_move.uci()}) | {ms:.1f} ms\n"
            f"WDL (White/Draw/Black): {ev['white']*100:.1f}% / {ev['draw']*100:.1f}% / {ev['black']*100:.1f}%\n"
            f"Predicted remaining: ~{ev['moves_left']:.1f} moves ({ev['plies_left']:.0f} plies)"
        )
    return f"Model: {meta['id']} | Best move: {board.san(best_move)} ({best_move.uci()}) | {ms:.1f} ms"


with gr.Blocks(title="ChessNet ZeroGPU Inspector") as gradio_demo:
    gr.Markdown("## ChessNet FEN Analyzer (ZeroGPU `.pt` & CPU `.onnx`) — [Quay lại bàn cờ chính](/)")
    fen_in = gr.Textbox(label="FEN", value=chess.STARTING_FEN)
    ckpt_in = gr.Dropdown(
        label="Checkpoint",
        choices=[c["id"] for c in manager.list_checkpoints()],
        value=(manager.list_checkpoints()[0]["id"] if manager.list_checkpoints() else None),
        allow_custom_value=True,
    )
    out_box = gr.Textbox(label="Prediction", lines=5)
    run_btn = gr.Button("Predict")
    run_btn.click(fn=gradio_predict_fen, inputs=[fen_in, ckpt_in], outputs=out_box)

app = FastAPI(title="ChessNet Play Demo")


@app.get("/")
def index():
    return FileResponse(UI_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/app.js")
def app_script():
    return FileResponse(UI_DIR / "app.js", media_type="application/javascript", headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    return {"status": "ok", "zerogpu": _HAS_SPACES, "checkpoints": len(manager.list_checkpoints())}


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


app = gr.mount_gradio_app(app, gradio_demo, path="/gradio")


if __name__ == "__main__":
    # ZeroGPU uses port 7861 internally; always bind the Space web app to GRADIO_SERVER_PORT (default 7860).
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
