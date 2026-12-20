"""Paired-opening tournament runner with PGN logging and clean adjudication."""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import chess
import chess.pgn

from chessnet.eval.agents import ChessAgent
from chessnet.eval.elo_stats import PairOutcome
from chessnet.eval.openings import Opening


@dataclass(frozen=True)
class GameRecord:
    """Result metadata of one completed chess game."""

    white: str
    black: str
    opening_eco: str
    opening_name: str
    result_str: str  # "1-0", "0-1", "1/2-1/2"
    score_white: float  # 1.0, 0.5, 0.0
    plies: int
    termination: str


def play_single_game(
    white: ChessAgent,
    black: ChessAgent,
    opening: Opening,
    max_plies: int = 200,
    round_label: str = "1",
    event_name: str = "ChessNet Elo Evaluation",
) -> tuple[GameRecord, chess.pgn.Game]:
    """Play one complete game starting from `opening` with full move history."""
    board = opening.to_board()
    opening_plies = len(board.move_stack)
    termination = "normal"

    while not board.is_game_over(claim_draw=True):
        if len(board.move_stack) - opening_plies >= max_plies:
            termination = "max_plies_adjudication"
            break
        agent = white if board.turn == chess.WHITE else black
        move = agent.select_move(board)
        board.push(move)

    if termination == "max_plies_adjudication":
        result_str = "1/2-1/2"
        score_white = 0.5
    else:
        outcome = board.outcome(claim_draw=True)
        assert outcome is not None
        result_str = outcome.result()
        termination = outcome.termination.name.lower()
        if outcome.winner is chess.WHITE:
            score_white = 1.0
        elif outcome.winner is chess.BLACK:
            score_white = 0.0
        else:
            score_white = 0.5

    # Build standard PGN from the starting position so every opening move is recorded
    pgn = chess.pgn.Game()
    pgn.headers["Event"] = event_name
    pgn.headers["Site"] = "Local Eval"
    pgn.headers["Date"] = _dt.date.today().strftime("%Y.%m.%d")
    pgn.headers["Round"] = round_label
    pgn.headers["White"] = white.name
    pgn.headers["Black"] = black.name
    pgn.headers["Result"] = result_str
    pgn.headers["ECO"] = opening.eco
    pgn.headers["Opening"] = opening.name
    pgn.headers["Termination"] = termination
    pgn.headers["PlyCount"] = str(len(board.move_stack))

    node = pgn
    for mv in board.move_stack:
        node = node.add_variation(mv)

    record = GameRecord(
        white=white.name,
        black=black.name,
        opening_eco=opening.eco,
        opening_name=opening.name,
        result_str=result_str,
        score_white=score_white,
        plies=len(board.move_stack),
        termination=termination,
    )
    return record, pgn


def play_paired_match(
    agent_a: ChessAgent,
    agent_b: ChessAgent,
    openings: Sequence[Opening],
    max_plies: int = 200,
    pgn_path: Path | None = None,
    event_name: str = "ChessNet Elo Evaluation",
    progress_cb: Callable[[int, int, PairOutcome], None] | None = None,
) -> tuple[list[PairOutcome], list[GameRecord]]:
    """Run a color-swapped paired-opening match between `agent_a` and `agent_b`.

    For each opening in `openings`, plays two games:
      1) agent_a (White) vs agent_b (Black)
      2) agent_b (White) vs agent_a (Black)
    Appends every completed game immediately to `pgn_path` if provided.
    """
    pairs: list[PairOutcome] = []
    games: list[GameRecord] = []

    pgn_file = None
    if pgn_path is not None:
        pgn_path.parent.mkdir(parents=True, exist_ok=True)
        pgn_file = pgn_path.open("a", encoding="utf-8")

    try:
        total = len(openings)
        for idx, opening in enumerate(openings, start=1):
            rec1, pgn1 = play_single_game(
                white=agent_a,
                black=agent_b,
                opening=opening,
                max_plies=max_plies,
                round_label=f"{idx}.1",
                event_name=event_name,
            )
            rec2, pgn2 = play_single_game(
                white=agent_b,
                black=agent_a,
                opening=opening,
                max_plies=max_plies,
                round_label=f"{idx}.2",
                event_name=event_name,
            )
            games.extend([rec1, rec2])

            if pgn_file is not None:
                print(pgn1, file=pgn_file, end="\n\n")
                print(pgn2, file=pgn_file, end="\n\n")
                pgn_file.flush()

            pair = PairOutcome(
                player_a=agent_a.name,
                player_b=agent_b.name,
                opening_eco=opening.eco,
                opening_name=opening.name,
                score_a_as_white=rec1.score_white,
                score_a_as_black=1.0 - rec2.score_white,
            )
            pairs.append(pair)
            if progress_cb is not None:
                progress_cb(idx, total, pair)
    finally:
        if pgn_file is not None:
            pgn_file.close()

    return pairs, games
