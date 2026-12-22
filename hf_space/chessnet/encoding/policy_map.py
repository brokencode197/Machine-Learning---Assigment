"""AlphaZero 4672 (8 x 8 x 73) canonical policy move encoding.

All moves are encoded from the active player's (P1) perspective:
- When White is to move, squares are unchanged.
- When Black is to move, squares are vertically mirrored (`chess.square_mirror`),
  which preserves kingside/queenside castling sides and makes P1's pawns always
  advance from lower ranks toward rank 7 (index 7).

Move planes per origin square (73 total):
- 0..55  : Queen-like sliding moves (8 compass directions x 7 distances).
           Covers regular moves, castling, and Queen promotions.
- 56..63 : Knight moves (8 L-shaped offsets).
- 64..72 : Underpromotions (3 directions [left, straight, right] x 3 pieces [N, B, R]).

Flatten convention (matches `ChessNet.policy`: `(B, 73, 8, 8).permute(0, 2, 3, 1).reshape(B, 4672)`):
    policy_index = square_index * 73 + move_plane
    where square_index = rank * 8 + file (0..63).
"""

from __future__ import annotations

import chess
import numpy as np

POLICY_MAPPING_VERSION = "alphazero_4672_8x8x73_v1"
NUM_SQUARES = 64
NUM_MOVE_PLANES = 73
POLICY_SIZE = NUM_SQUARES * NUM_MOVE_PLANES  # 4672

# 8 compass directions as (delta_rank, delta_file): N, NE, E, SE, S, SW, W, NW
QUEEN_DIRS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
)
_QUEEN_DIR_TO_IDX: dict[tuple[int, int], int] = {
    d: i for i, d in enumerate(QUEEN_DIRS)
}

# 8 knight offsets as (delta_rank, delta_file)
KNIGHT_DELTAS: tuple[tuple[int, int], ...] = (
    (2, 1),
    (1, 2),
    (-1, 2),
    (-2, 1),
    (-2, -1),
    (-1, -2),
    (1, -2),
    (2, -1),
)
_KNIGHT_DELTA_TO_IDX: dict[tuple[int, int], int] = {
    d: i for i, d in enumerate(KNIGHT_DELTAS)
}

UNDERPROMO_PIECES: tuple[int, ...] = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
_UNDERPROMO_TO_IDX: dict[int, int] = {
    p: i for i, p in enumerate(UNDERPROMO_PIECES)
}


def orient_square(sq: int, turn: chess.Color) -> int:
    """Orient a square to the active player's (P1) canonical perspective."""
    return sq if turn == chess.WHITE else chess.square_mirror(sq)


def encode_move(move: chess.Move, turn: chess.Color) -> int:
    """Encode a legal chess.Move into an integer index in [0, 4671]."""
    from_sq = orient_square(move.from_square, turn)
    to_sq = orient_square(move.to_square, turn)

    from_rank, from_file = from_sq >> 3, from_sq & 7
    to_rank, to_file = to_sq >> 3, to_sq & 7
    dr = to_rank - from_rank
    df = to_file - from_file

    if move.promotion is not None and move.promotion != chess.QUEEN:
        if dr != 1 or df not in (-1, 0, 1):
            raise ValueError(
                f"Invalid underpromotion move {move.uci()} for turn={turn}"
            )
        dir_idx = df + 1  # -1 -> 0 (left), 0 -> 1 (straight), +1 -> 2 (right)
        piece_idx = _UNDERPROMO_TO_IDX[move.promotion]
        plane = 64 + dir_idx * 3 + piece_idx
    elif (dr, df) in _KNIGHT_DELTA_TO_IDX:
        plane = 56 + _KNIGHT_DELTA_TO_IDX[(dr, df)]
    else:
        dist = max(abs(dr), abs(df))
        if dist == 0 or not (dr == 0 or df == 0 or abs(dr) == abs(df)):
            raise ValueError(
                f"Cannot encode non-queen/non-knight move {move.uci()}"
            )
        sr = 0 if dr == 0 else (1 if dr > 0 else -1)
        sf = 0 if df == 0 else (1 if df > 0 else -1)
        dir_idx = _QUEEN_DIR_TO_IDX[(sr, sf)]
        plane = dir_idx * 7 + (dist - 1)

    return from_sq * NUM_MOVE_PLANES + plane


def decode_move(index: int, board: chess.Board) -> chess.Move:
    """Decode a policy index in [0, 4671] back into a chess.Move on `board`."""
    if not (0 <= index < POLICY_SIZE):
        raise ValueError(f"Policy index out of range: {index}")

    from_sq = index // NUM_MOVE_PLANES
    plane = index % NUM_MOVE_PLANES
    from_rank, from_file = from_sq >> 3, from_sq & 7

    promotion: int | None = None
    if plane >= 64:
        sub = plane - 64
        df = (sub // 3) - 1
        dr = 1
        promotion = UNDERPROMO_PIECES[sub % 3]
    elif plane >= 56:
        dr, df = KNIGHT_DELTAS[plane - 56]
    else:
        dir_idx = plane // 7
        dist = (plane % 7) + 1
        sr, sf = QUEEN_DIRS[dir_idx]
        dr, df = sr * dist, sf * dist

    to_rank = from_rank + dr
    to_file = from_file + df
    if not (0 <= to_rank < 8 and 0 <= to_file < 8):
        raise ValueError(
            f"Decoded off-board target ({to_rank}, {to_file}) from index {index}"
        )

    to_sq = (to_rank << 3) | to_file
    real_from = orient_square(from_sq, board.turn)
    real_to = orient_square(to_sq, board.turn)

    # Queen promotions share the regular 1-step forward/diagonal planes
    if (
        promotion is None
        and to_rank == 7
        and board.piece_type_at(real_from) == chess.PAWN
    ):
        promotion = chess.QUEEN

    return chess.Move(real_from, real_to, promotion=promotion)


def encode_legal_moves(board: chess.Board) -> np.ndarray:
    """Return sorted uint16 array of canonical policy indices for all legal moves."""
    turn = board.turn
    indices = [encode_move(move, turn) for move in board.legal_moves]
    indices.sort()
    return np.asarray(indices, dtype=np.uint16)


def decode_legal_mask(indices: np.ndarray) -> np.ndarray:
    """Decode compact uint16 legal move indices into a (4672,) boolean mask."""
    mask = np.zeros(POLICY_SIZE, dtype=np.bool_)
    if len(indices) > 0:
        mask[indices] = True
    return mask


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return a boolean mask of shape (4672,) marking legal moves for `board`."""
    return decode_legal_mask(encode_legal_moves(board))
