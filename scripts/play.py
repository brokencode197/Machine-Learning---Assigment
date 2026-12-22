"""Serve a local chess board backed by a ChessNet PyTorch (.pt) or ONNX (.onnx) checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import chess
import numpy as np
from flask import Flask, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chessnet.encoding.planes import VersionType, encode_board
from chessnet.encoding.policy_map import encode_move, legal_move_mask

UI = Path(__file__).with_name("play_ui")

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
    """ONNX Runtime CPU predictor matching `NeuralPredictor.predict` + WDL/plies evaluation."""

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
        if board.is_game_over(claim_draw=True):
            raise ValueError("Terminal boards must be handled before prediction")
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

    def evaluate(self, board: chess.Board) -> dict | None:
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


def evaluate_position(board: chess.Board, predictor: Any) -> dict | None:
    """Return WDL (White perspective) and predicted plies/moves left for the current board."""
    if board.is_game_over(claim_draw=True):
        return None
    if isinstance(predictor, OnnxPredictor):
        return predictor.evaluate(board)

    import torch
    from chessnet.models import WDLPOutput, scalar_value

    with torch.inference_mode():
        device = next(predictor.model.parameters()).device
        features = encode_board(board, version=predictor.model.version, dtype=np.float32)
        x = torch.from_numpy(features).unsqueeze(0).to(device)
        _, value_output = predictor.model(x)
        if isinstance(value_output, WDLPOutput):
            probs = value_output.wdl_logits[0].float().softmax(dim=0).cpu().tolist()
            # probs = [loss, draw, win] from side-to-move perspective -> normalize to White perspective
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
        val = float(scalar_value(value_output)[0].item())
        white_val = val if board.turn == chess.WHITE else -val
        return {
            "white": None,
            "draw": None,
            "black": None,
            "value": round(white_val, 4),
            "plies_left": None,
            "moves_left": None,
        }


def play_turn(request: dict, predictor: Any) -> dict:
    if not isinstance(request, dict):
        raise ValueError("Expected a JSON object.")
    history = request.get("moves", [])
    color = request.get("color", "white")
    if color not in ("white", "black") or not isinstance(history, list):
        raise ValueError("Invalid color or move history.")
    human = color == "white"
    board = chess.Board()
    san = []
    for uci in history:
        if not isinstance(uci, str) or board.is_game_over(claim_draw=True):
            raise ValueError("Invalid move history.")
        move = board.parse_uci(uci)
        if not move:
            raise ValueError("Null moves are unavailable.")
        san.append(board.san(move))
        board.push(move)

    reply = None
    if board.turn != human and not board.is_game_over(claim_draw=True):
        probabilities, _ = predictor.predict(board)
        move = max(
            board.legal_moves,
            key=lambda candidate: probabilities[encode_move(candidate, board.turn)],
        )
        reply = move.uci()
        san.append(board.san(move))
        board.push(move)

    outcome = board.outcome(claim_draw=True)
    evaluation = evaluate_position(board, predictor) if outcome is None else None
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
    }


def load_predictor(checkpoint: Path, num_threads: int = 2) -> tuple[Any, dict[str, Any]]:
    """Load either an ONNX (`.onnx`) or PyTorch (`.pt`) checkpoint."""
    if checkpoint.suffix.lower() == ".onnx":
        predictor = OnnxPredictor(checkpoint, num_threads=num_threads)
        info = {
            "checkpoint": checkpoint.name,
            "version": predictor.version,
            "head": predictor.head,
            "kernel": "onnx",
            "backend": "onnxruntime",
        }
        return predictor, info

    import torch
    from chessnet.models import ChessNet, NeuralPredictor

    torch.set_num_threads(num_threads)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ChessNet(**payload["model_config"])
    model.load_state_dict(payload["model_state_dict"])
    predictor = NeuralPredictor(model)
    info = {"checkpoint": checkpoint.name, "backend": "pytorch", **payload["model_config"]}
    return predictor, info


def create_app(checkpoint: Path, num_threads: int = 2) -> Flask:
    predictor, model_meta = load_predictor(checkpoint, num_threads=num_threads)
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 32768

    @app.get("/")
    def index():
        return send_from_directory(UI, "index.html", max_age=0)

    @app.get("/app.js")
    def app_script():
        return send_from_directory(UI, "app.js", max_age=0)

    @app.get("/model")
    def model_info():
        return model_meta

    @app.post("/turn")
    def turn():
        try:
            return play_turn(request.get_json(silent=True), predictor)
        except ValueError as exc:
            return {"error": str(exc)}, 400

    @app.errorhandler(413)
    def request_too_large(_error):
        return {"error": "Lịch sử nước đi vượt kích thước cho phép."}, 413

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/smoke.best.pt")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for inference")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    app = create_app(args.checkpoint, num_threads=args.threads)
    app.run(host="127.0.0.1", port=args.port, use_reloader=False, threaded=False)


if __name__ == "__main__":
    main()
