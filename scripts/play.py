"""Serve a local chess board backed by a supervised ChessNet checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import torch
from flask import Flask, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chessnet.encoding.policy_map import encode_move
from chessnet.models import ChessNet, NeuralPredictor

UI = Path(__file__).with_name("play_ui")


def play_turn(request: dict, predictor: NeuralPredictor) -> dict:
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
    return {
        "moves": [move.uci() for move in board.move_stack],
        "san": san,
        "pieces": {chess.square_name(sq): piece.symbol() for sq, piece in board.piece_map().items()},
        "legal": [move.uci() for move in board.legal_moves] if outcome is None else [],
        "reply": reply,
        "check": chess.square_name(board.king(board.turn)) if board.is_check() else None,
        "result": outcome.result() if outcome else None,
        "ending": outcome.termination.name.lower() if outcome else None,
    }


def create_app(checkpoint: Path) -> Flask:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ChessNet(**payload["model_config"])
    model.load_state_dict(payload["model_state_dict"])
    predictor = NeuralPredictor(model)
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
        return {"checkpoint": checkpoint.name, **payload["model_config"]}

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
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    torch.set_num_threads(2)
    app = create_app(args.checkpoint)
    app.run(host="127.0.0.1", port=args.port, use_reloader=False, threaded=False)


if __name__ == "__main__":
    main()
