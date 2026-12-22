"""Standard UCI chess engine wrapper for any trained ChessNet checkpoint.

Allows plugging any ChessNet checkpoint (M1-M4, lc0 112-plane or FX 51-plane)
directly into Fastchess, CuteChess-CLI, Arena, or Lichess Bot.

Example:
    python scripts/uci_engine.py --checkpoint checkpoints/m4_kingbase200k/best.pt --mode mcts --sims 64
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chessnet.eval.agents import (
    ChessAgent,
    MCTSAgent,
    PolicyAgent,
    load_checkpoint_model,
)


def parse_position_command(tokens: list[str]) -> chess.Board:
    """Parse a UCI `position` command into a chess.Board with full move_stack."""
    if len(tokens) < 2:
        return chess.Board()

    idx = 1
    if tokens[idx] == "startpos":
        board = chess.Board()
        idx += 1
    elif tokens[idx] == "fen":
        idx += 1
        fen_parts: list[str] = []
        while idx < len(tokens) and tokens[idx] != "moves":
            fen_parts.append(tokens[idx])
            idx += 1
        board = chess.Board(" ".join(fen_parts))
    else:
        board = chess.Board()

    if idx < len(tokens) and tokens[idx] == "moves":
        for uci_move in tokens[idx + 1 :]:
            board.push_uci(uci_move)

    return board


def run_uci_loop(agent: ChessAgent, engine_name: str) -> None:
    """Run a standard stdin/stdout UCI protocol loop."""
    board = chess.Board()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "uci":
            print(f"id name {engine_name}", flush=True)
            print("id author ChessNet Assignment", flush=True)
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            board = parse_position_command(tokens)
        elif cmd == "go":
            if board.is_game_over(claim_draw=True):
                print("bestmove 0000", flush=True)
            else:
                move = agent.select_move(board)
                print(f"bestmove {move.uci()}", flush=True)
        elif cmd == "stop":
            continue
        elif cmd == "quit":
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("policy", "mcts"), default="mcts")
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--leaf-batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    model, cfg, _ = load_checkpoint_model(args.checkpoint, device=args.device)
    engine_name = args.name or f"ChessNet-{cfg.get('version')}-{cfg.get('kernel')}-{args.mode}"
    if args.mode == "policy":
        agent: ChessAgent = PolicyAgent(name=engine_name, model=model, use_fp16=args.fp16)
    else:
        agent = MCTSAgent(
            name=engine_name,
            model=model,
            simulations=args.sims,
            c_puct=args.c_puct,
            leaf_batch_size=args.leaf_batch_size,
            use_fp16=args.fp16,
        )

    try:
        run_uci_loop(agent, engine_name)
    finally:
        agent.close()


if __name__ == "__main__":
    main()
