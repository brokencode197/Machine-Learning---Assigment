"""Curated balanced ECO opening suite for paired-opening chess evaluation.

Each opening specifies 6-8 plies of sound, classical ECO theory spanning
codes A00-E99 so that color-swapped match pairs test diverse pawn structures
(open, semi-open, closed, Indian, and flank systems) without opening bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn


@dataclass(frozen=True)
class Opening:
    """Single classical opening line used as a starting position for a pair."""

    eco: str
    name: str
    moves_san: tuple[str, ...]

    def to_board(self) -> chess.Board:
        """Build a chess.Board with full move_stack history preserved."""
        board = chess.Board()
        for san in self.moves_san:
            board.push_san(san)
        return board

    def to_uci_moves(self) -> list[str]:
        """Return the opening line as UCI strings."""
        board = self.to_board()
        return [move.uci() for move in board.move_stack]


# 40 balanced classical openings spanning ECO A00-E99 (6-8 plies each).
DEFAULT_OPENINGS: tuple[Opening, ...] = (
    # Flank & Reti / English (A)
    Opening("A04", "Reti Opening", ("Nf3", "d5", "g3", "Nf6", "Bg2", "c6")),
    Opening("A07", "King's Indian Attack", ("Nf3", "d5", "g3", "c5", "Bg2", "Nc6")),
    Opening("A13", "English: Agincourt Defense", ("c4", "e6", "Nf3", "d5", "g3", "Nf6")),
    Opening("A16", "English: Anglo-Indian", ("c4", "Nf6", "Nc3", "d5", "cxd5", "Nxd5")),
    Opening("A22", "English: Reversed Sicilian", ("c4", "e5", "Nc3", "Nf6", "Nf3", "Nc6")),
    Opening("A30", "English: Symmetrical", ("c4", "c5", "Nf3", "Nf6", "Nc3", "Nc6")),
    Opening("A45", "Trompowsky / Indian Game", ("d4", "Nf6", "Bf4", "d5", "e3", "c5")),
    Opening("A52", "Benoni / Indian Setup", ("d4", "Nf6", "c4", "c5", "d5", "e6")),
    # Semi-Open Games: Caro-Kann, Pirc, Sicilian (B)
    Opening("B01", "Scandinavian Defense", ("e4", "d5", "exd5", "Qxd5", "Nc3", "Qa5")),
    Opening("B06", "Modern Defense", ("e4", "g6", "d4", "Bg7", "Nc3", "d6")),
    Opening("B07", "Pirc Defense", ("e4", "d6", "d4", "Nf6", "Nc3", "g6")),
    Opening("B12", "Caro-Kann: Advance", ("e4", "c6", "d4", "d5", "e5", "Bf5")),
    Opening("B13", "Caro-Kann: Exchange", ("e4", "c6", "d4", "d5", "exd5", "cxd5")),
    Opening("B18", "Caro-Kann: Classical", ("e4", "c6", "d4", "d5", "Nc3", "dxe4")),
    Opening("B22", "Sicilian: Alapin", ("e4", "c5", "c3", "Nf6", "e5", "Nd5")),
    Opening("B23", "Sicilian: Closed", ("e4", "c5", "Nc3", "Nc6", "g3", "g6")),
    Opening("B30", "Sicilian: Rossolimo", ("e4", "c5", "Nf3", "Nc6", "Bb5", "g6")),
    Opening("B33", "Sicilian: Sveshnikov", ("e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "Nf6")),
    Opening("B40", "Sicilian: Pin / e6", ("e4", "c5", "Nf3", "e6", "d4", "cxd4", "Nxd4", "a6")),
    Opening("B50", "Sicilian: Classical d6", ("e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6")),
    # Open Games & French (C)
    Opening("C01", "French: Exchange", ("e4", "e6", "d4", "d5", "exd5", "exd5")),
    Opening("C02", "French: Advance", ("e4", "e6", "d4", "d5", "e5", "c5")),
    Opening("C05", "French: Tarrasch", ("e4", "e6", "d4", "d5", "Nd2", "Nf6")),
    Opening("C11", "French: Classical", ("e4", "e6", "d4", "d5", "Nc3", "Nf6")),
    Opening("C42", "Petrov's Defense", ("e4", "e5", "Nf3", "Nf6", "Nxe5", "d6")),
    Opening("C45", "Scotch Game", ("e4", "e5", "Nf3", "Nc6", "d4", "exd4", "Nxd4", "Nf6")),
    Opening("C47", "Four Knights Game", ("e4", "e5", "Nf3", "Nc6", "Nc3", "Nf6")),
    Opening("C50", "Italian: Giuoco Piano", ("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5")),
    Opening("C55", "Italian: Two Knights", ("e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6")),
    Opening("C65", "Ruy Lopez: Berlin", ("e4", "e5", "Nf3", "Nc6", "Bb5", "Nf6")),
    Opening("C78", "Ruy Lopez: Morphy Defense", ("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6")),
    # Closed Games: QGD, Slav, Catalan, Grunfeld (D)
    Opening("D02", "London System", ("d4", "d5", "Nf3", "Nf6", "Bf4", "e6")),
    Opening("D11", "Slav Defense", ("d4", "d5", "c4", "c6", "Nf3", "Nf6")),
    Opening("D30", "Queen's Gambit Declined", ("d4", "d5", "c4", "e6", "Nf3", "Nf6")),
    Opening("D35", "QGD: Exchange Variation", ("d4", "d5", "c4", "e6", "Nc3", "Nf6")),
    Opening("D85", "Grunfeld Defense", ("d4", "Nf6", "c4", "g6", "Nc3", "d5")),
    # Indian Defenses (E)
    Opening("E04", "Catalan Opening", ("d4", "Nf6", "c4", "e6", "g3", "d5")),
    Opening("E12", "Queen's Indian Defense", ("d4", "Nf6", "c4", "e6", "Nf3", "b6")),
    Opening("E20", "Nimzo-Indian Defense", ("d4", "Nf6", "c4", "e6", "Nc3", "Bb4")),
    Opening("E61", "King's Indian Defense", ("d4", "Nf6", "c4", "g6", "Nc3", "Bg7")),
)


def get_default_openings(limit: int | None = None) -> list[Opening]:
    """Return up to `limit` curated openings (all 40 if limit is None)."""
    if limit is None:
        return list(DEFAULT_OPENINGS)
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if limit <= len(DEFAULT_OPENINGS):
        # Stride evenly across ECO categories A..E when using a subset.
        if limit == len(DEFAULT_OPENINGS):
            return list(DEFAULT_OPENINGS)
        indices = [
            int(round(i * (len(DEFAULT_OPENINGS) - 1) / max(limit - 1, 1)))
            for i in range(limit)
        ]
        # Deduplicate while preserving order in case rounding collides.
        seen: set[int] = set()
        selected: list[Opening] = []
        for idx in indices:
            if idx not in seen:
                seen.add(idx)
                selected.append(DEFAULT_OPENINGS[idx])
        for idx, opening in enumerate(DEFAULT_OPENINGS):
            if len(selected) >= limit:
                break
            if idx not in seen:
                seen.add(idx)
                selected.append(opening)
        return selected
    raise ValueError(
        f"Requested {limit} openings, but default suite has {len(DEFAULT_OPENINGS)}"
    )


def load_openings_from_pgn(path: Path, max_plies: int = 8, limit: int | None = None) -> list[Opening]:
    """Load opening lines from an external PGN book file."""
    openings: list[Opening] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        idx = 0
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            idx += 1
            board = game.board()
            san_moves: list[str] = []
            for move in game.mainline_moves():
                if len(san_moves) >= max_plies:
                    break
                san_moves.append(board.san(move))
                board.push(move)
            if not san_moves:
                continue
            eco = game.headers.get("ECO", f"P{idx:02d}")
            name = game.headers.get("Opening", f"Book Line {idx}")
            openings.append(Opening(eco=eco, name=name, moves_san=tuple(san_moves)))
            if limit is not None and len(openings) >= limit:
                break
    return openings
