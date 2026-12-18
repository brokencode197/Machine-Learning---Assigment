"""Plane-based chess input representations (Table 3 of Czech et al., 2024).

Implements both:
- version="v1" (Inputs V1.0 without `is960`): 38 planes of shape (38, 8, 8)
- version="v2" (Inputs V2.0 without `is960`): 51 planes of shape (51, 8, 8)

Orientation convention:
- Always from the active player's (P1) canonical perspective.
- When Black is to move, all spatial planes are vertically mirrored (`rank -> 7 - rank`)
  while files a..h are preserved, matching `policy_map.orient_square`.
- Integer planes are scaled into [-1.0, 1.0] for numerical stability (Section 3).
"""

from __future__ import annotations

from typing import Literal, Sequence

import chess
import numpy as np

VersionType = Literal["v1", "v2"]

PIECE_TYPES: tuple[int, ...] = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)
MATERIAL_PIECE_TYPES: tuple[int, ...] = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
)

# Scaling reference maxima so all integer planes stay cleanly in [-1, 1]
NO_PROGRESS_MAX = 100.0  # 50-move rule = 100 half-moves
TOTAL_MOVE_MAX = 200.0  # fullmove number reference extreme
# Extreme counts per piece type (allows distinguishing promoted pieces cleanly)
MATERIAL_MAX = np.array([8.0, 3.0, 3.0, 3.0, 2.0], dtype=np.float32)

# Canonical checkerboard pattern (fixed across colors so it does not leak `Color*`)
_ROWS, _COLS = np.indices((8, 8))
CHECKERBOARD_PLANE: np.ndarray = ((_ROWS + _COLS) % 2 == 1).astype(np.float32)

_LAST_MOVE_NAMES: list[str] = []
for _i in range(1, 9):
    _LAST_MOVE_NAMES.append(f"last_move_{_i}_origin")
    _LAST_MOVE_NAMES.append(f"last_move_{_i}_target")

V1_PLANE_NAMES: tuple[str, ...] = (
    "p1_pawns",
    "p1_knights",
    "p1_bishops",
    "p1_rooks",
    "p1_queens",
    "p1_king",
    "p2_pawns",
    "p2_knights",
    "p2_bishops",
    "p2_rooks",
    "p2_queens",
    "p2_king",
    "rep_1",
    "rep_2",
    "en_passant",
    "color",
    "total_move_count",
    "p1_castling_kingside",
    "p1_castling_queenside",
    "p2_castling_kingside",
    "p2_castling_queenside",
    "no_progress_count",
    *_LAST_MOVE_NAMES,
)

V2_PLANE_NAMES: tuple[str, ...] = (
    "p1_pawns",
    "p1_knights",
    "p1_bishops",
    "p1_rooks",
    "p1_queens",
    "p1_king",
    "p2_pawns",
    "p2_knights",
    "p2_bishops",
    "p2_rooks",
    "p2_queens",
    "p2_king",
    "rep_1",
    "rep_2",
    "en_passant",
    "p1_castling_kingside",
    "p1_castling_queenside",
    "p2_castling_kingside",
    "p2_castling_queenside",
    "no_progress_count",
    *_LAST_MOVE_NAMES,
    "p1_piece_mask",
    "p2_piece_mask",
    "checkerboard",
    "p1_pawn_diff",
    "p1_knight_diff",
    "p1_bishop_diff",
    "p1_rook_diff",
    "p1_queen_diff",
    "opposite_color_bishops",
    "checkers",
    "p1_pawn_count",
    "p1_knight_count",
    "p1_bishop_count",
    "p1_rook_count",
    "p1_queen_count",
)

NUM_PLANES_V1 = len(V1_PLANE_NAMES)  # 38 (Table 3 V1.0 without is960)
NUM_PLANES_V2 = len(V2_PLANE_NAMES)  # 51 (Table 3 V2.0 without is960)

assert NUM_PLANES_V1 == 38
assert NUM_PLANES_V2 == 51


def get_num_planes(version: VersionType) -> int:
    if version == "v1":
        return NUM_PLANES_V1
    if version == "v2":
        return NUM_PLANES_V2
    raise ValueError(f"Unknown representation version: {version!r}. Use 'v1' or 'v2'.")


def get_plane_names(version: VersionType) -> tuple[str, ...]:
    if version == "v1":
        return V1_PLANE_NAMES
    if version == "v2":
        return V2_PLANE_NAMES
    raise ValueError(f"Unknown representation version: {version!r}. Use 'v1' or 'v2'.")


def bitboards_to_planes(bitboards: np.ndarray) -> np.ndarray:
    """Unpack 1D uint64 bitboards of shape (K,) into float32 planes (K, 8, 8).

    Bit `sq = rank * 8 + file` maps to `out[:, rank, file]`.
    """
    bb = np.ascontiguousarray(bitboards, dtype="<u8")
    bits = np.unpackbits(bb.view(np.uint8), bitorder="little")
    return bits.reshape(bb.shape[0], 8, 8).astype(np.float32)


def scale_no_progress(halfmove_clock: int | float) -> float:
    """Scale FEN halfmove clock [0, 100] -> [-1.0, 1.0]."""
    return float(np.clip((halfmove_clock / (NO_PROGRESS_MAX * 0.5)) - 1.0, -1.0, 1.0))


def scale_total_moves(fullmove_number: int | float) -> float:
    """Scale UCI fullmove number [0, 200] -> [-1.0, 1.0]."""
    return float(np.clip((fullmove_number / (TOTAL_MOVE_MAX * 0.5)) - 1.0, -1.0, 1.0))


def scale_material_diff(diff: np.ndarray) -> np.ndarray:
    """Scale P1 - P2 material difference per piece type into [-1.0, 1.0]."""
    return np.clip(diff.astype(np.float32) / MATERIAL_MAX, -1.0, 1.0)


def scale_material_count(counts: np.ndarray) -> np.ndarray:
    """Scale P1 material count per piece type into [-1.0, 1.0]."""
    return np.clip(2.0 * (counts.astype(np.float32) / MATERIAL_MAX) - 1.0, -1.0, 1.0)


def _orient_bb(bb: int, turn: chess.Color) -> int:
    return bb if turn == chess.WHITE else chess.flip_vertical(bb)


def has_opposite_color_bishops(board: chess.Board) -> bool:
    """True iff each side has exactly one bishop and they are on opposite colors."""
    w_bishops = int(board.pieces_mask(chess.BISHOP, chess.WHITE))
    b_bishops = int(board.pieces_mask(chess.BISHOP, chess.BLACK))
    if w_bishops.bit_count() != 1 or b_bishops.bit_count() != 1:
        return False
    w_light = bool(w_bishops & chess.BB_LIGHT_SQUARES)
    b_light = bool(b_bishops & chess.BB_LIGHT_SQUARES)
    return w_light != b_light


def extract_raw_features(
    board: chess.Board,
    last_moves: Sequence[chess.Move] | None = None,
    repetition_count: int | None = None,
) -> tuple[np.ndarray, int, int, int, np.ndarray, np.ndarray]:
    """Extract canonical raw features from `board` for compact storage or encoding.

    Returns:
        bitboards: uint64 array of length 30:
            [0..5]   P1 pieces (P, N, B, R, Q, K)
            [6..11]  P2 pieces (P, N, B, R, Q, K)
            [12]     En-passant square
            [13..28] Last 8 moves (origin, target) from most recent to oldest
            [29]     Checkers (opponent pieces giving check to P1)
        flags: uint8 bitfield:
            bit 0: rep_1 (position occurred >= 2 times)
            bit 1: rep_2 (position occurred >= 3 times)
            bit 2: is_white (color)
            bit 3: p1_castling_kingside
            bit 4: p1_castling_queenside
            bit 5: p2_castling_kingside
            bit 6: p2_castling_queenside
            bit 7: opposite_color_bishops
        fullmove_number: uint16 (clipped to 65535)
        halfmove_clock: uint8 (clipped to 255)
        p1_mat_count: int8 array of length 5 (P, N, B, R, Q)
        p1_mat_diff: int8 array of length 5 (P1 - P2 for P, N, B, R, Q)
    """
    turn = board.turn
    p1 = turn
    p2 = not turn

    bb = np.zeros(30, dtype=np.uint64)
    p1_counts = np.zeros(5, dtype=np.int8)
    p2_counts = np.zeros(5, dtype=np.int8)

    for i, pt in enumerate(PIECE_TYPES):
        m1 = int(board.pieces_mask(pt, p1))
        m2 = int(board.pieces_mask(pt, p2))
        bb[i] = _orient_bb(m1, turn)
        bb[6 + i] = _orient_bb(m2, turn)
        if i < 5:
            p1_counts[i] = m1.bit_count()
            p2_counts[i] = m2.bit_count()

    # En-passant square (only if legal en-passant capture is actually possible)
    if board.ep_square is not None and board.has_legal_en_passant():
        ep_sq = board.ep_square if turn == chess.WHITE else chess.square_mirror(board.ep_square)
        bb[12] = np.uint64(1) << np.uint64(ep_sq)

    # Last 8 moves (most recent first)
    history = board.move_stack if last_moves is None else last_moves
    hist_len = len(history)
    num_hist = min(8, hist_len)
    for k in range(num_hist):
        mv = history[hist_len - 1 - k]
        o_sq = mv.from_square if turn == chess.WHITE else chess.square_mirror(mv.from_square)
        t_sq = mv.to_square if turn == chess.WHITE else chess.square_mirror(mv.to_square)
        bb[13 + 2 * k] = np.uint64(1) << np.uint64(o_sq)
        bb[13 + 2 * k + 1] = np.uint64(1) << np.uint64(t_sq)

    # Checkers
    checkers = int(board.checkers())
    if checkers:
        bb[29] = _orient_bb(checkers, turn)

    # Repetitions
    if repetition_count is not None:
        rep_1 = repetition_count >= 2
        rep_2 = repetition_count >= 3
    else:
        rep_1 = board.is_repetition(2)
        rep_2 = board.is_repetition(3) if rep_1 else False

    flags = (
        (int(rep_1) << 0)
        | (int(rep_2) << 1)
        | (int(turn == chess.WHITE) << 2)
        | (int(board.has_kingside_castling_rights(p1)) << 3)
        | (int(board.has_queenside_castling_rights(p1)) << 4)
        | (int(board.has_kingside_castling_rights(p2)) << 5)
        | (int(board.has_queenside_castling_rights(p2)) << 6)
        | (int(has_opposite_color_bishops(board)) << 7)
    )

    fullmove = min(int(board.fullmove_number), 65535)
    halfmove = min(int(board.halfmove_clock), 255)
    mat_diff = (p1_counts - p2_counts).astype(np.int8)

    return bb, flags, fullmove, halfmove, p1_counts, mat_diff


def decode_planes_from_raw(
    bitboards: np.ndarray,
    flags: int,
    fullmove_number: int,
    halfmove_clock: int,
    p1_mat_count: np.ndarray,
    p1_mat_diff: np.ndarray,
    version: VersionType = "v2",
) -> np.ndarray:
    """Reconstruct exact (C, 8, 8) float32 tensor from compact raw features.

    Args:
        version: "v1" -> (38, 8, 8), "v2" -> (51, 8, 8) (both omit `is960`).
    """
    if version not in ("v1", "v2"):
        raise ValueError(f"Unknown version: {version!r}. Expected 'v1' or 'v2'.")

    rep_1 = float((flags >> 0) & 1)
    rep_2 = float((flags >> 1) & 1)
    is_white = float((flags >> 2) & 1)
    p1_ck = float((flags >> 3) & 1)
    p1_cq = float((flags >> 4) & 1)
    p2_ck = float((flags >> 5) & 1)
    p2_cq = float((flags >> 6) & 1)
    ocb = float((flags >> 7) & 1)

    no_prog = scale_no_progress(halfmove_clock)

    if version == "v1":
        # Spatial bitboards needed: [0..12] (13) + [13..28] (16) = 29 bitboards
        spatial = bitboards_to_planes(bitboards[:29])
        out = np.empty((NUM_PLANES_V1, 8, 8), dtype=np.float32)
        out[0:12] = spatial[0:12]       # P1 & P2 pieces
        out[12] = rep_1
        out[13] = rep_2
        out[14] = spatial[12]           # en-passant
        out[15] = is_white              # Color*
        out[16] = scale_total_moves(fullmove_number)  # Total move count*
        out[17] = p1_ck
        out[18] = p1_cq
        out[19] = p2_ck
        out[20] = p2_cq
        out[21] = no_prog
        out[22:38] = spatial[13:29]     # Last 8 moves (16 planes)
        return out

    # version == "v2" (51 planes)
    # Compute grouped piece masks via bitwise OR before unpacking (fast!)
    p1_mask_bb = np.bitwise_or.reduce(bitboards[0:6])
    p2_mask_bb = np.bitwise_or.reduce(bitboards[6:12])
    v2_bbs = np.empty(32, dtype=np.uint64)
    v2_bbs[:30] = bitboards[:30]
    v2_bbs[30] = p1_mask_bb
    v2_bbs[31] = p2_mask_bb
    spatial = bitboards_to_planes(v2_bbs)

    out = np.empty((NUM_PLANES_V2, 8, 8), dtype=np.float32)
    out[0:12] = spatial[0:12]           # P1 & P2 pieces
    out[12] = rep_1
    out[13] = rep_2
    out[14] = spatial[12]               # en-passant
    # Color* and Total move count* omitted in V2.0
    out[15] = p1_ck
    out[16] = p1_cq
    out[17] = p2_ck
    out[18] = p2_cq
    out[19] = no_prog
    out[20:36] = spatial[13:29]         # Last 8 moves (16 planes)
    # FX additions (15 planes)
    out[36] = spatial[30]               # P1 piece mask
    out[37] = spatial[31]               # P2 piece mask
    out[38] = CHECKERBOARD_PLANE        # Checkerboard
    mat_diff_scaled = scale_material_diff(p1_mat_diff)
    for i in range(5):
        out[39 + i] = mat_diff_scaled[i]
    out[44] = ocb                       # Opposite color bishops*
    out[45] = spatial[29]               # Checkers
    mat_count_scaled = scale_material_count(p1_mat_count)
    for i in range(5):
        out[46 + i] = mat_count_scaled[i]
    return out


def encode_board(
    board: chess.Board,
    version: VersionType = "v2",
    last_moves: Sequence[chess.Move] | None = None,
    repetition_count: int | None = None,
) -> np.ndarray:
    """Encode a `chess.Board` directly into a (38, 8, 8) or (51, 8, 8) float32 tensor."""
    raw = extract_raw_features(
        board, last_moves=last_moves, repetition_count=repetition_count
    )
    return decode_planes_from_raw(*raw, version=version)
