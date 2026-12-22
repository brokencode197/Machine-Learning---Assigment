"""Plane-based chess input representations for Lc0 (112) and AlphaZero-FX (51).

Implements:
- version="lc0"  (Lc0 INPUT_CLASSICAL_112_PLANE): 112 planes of shape (112, 8, 8)
- version="v2"   (Czech et al., 2024 Inputs V2.0 without `is960`): 51 planes of shape (51, 8, 8)
- version="v1"   (Czech et al., 2024 Inputs V1.0 without `is960`): 38 planes of shape (38, 8, 8)
- version="fx52" (V2.0 with all-zero `is960` plane for backward compatibility): 52 planes

Coordinate & orientation convention (shared by all encoders and `policy_map`):
- Always from the active player's (P1) canonical perspective.
- Square index `sq = rank * 8 + file` maps to `planes[:, rank, file]`.
- When Black is to move, all spatial planes are vertically mirrored (`rank -> 7 - rank`,
  preserving files a..h and kingside/queenside castling sides), matching `orient_square`.
"""

from __future__ import annotations

from typing import Literal, Sequence

import chess
import numpy as np

VersionType = Literal["v1", "v2", "fx52", "lc0"]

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

# Scaling reference maxima so all FX integer planes stay cleanly in [-1, 1]
NO_PROGRESS_MAX = 100.0  # 50-move rule = 100 half-moves
TOTAL_MOVE_MAX = 200.0   # fullmove number reference extreme
# Extreme counts per piece type (allows distinguishing promoted pieces cleanly)
MATERIAL_MAX = np.array([8.0, 3.0, 3.0, 3.0, 2.0], dtype=np.float32)

# Canonical checkerboard pattern (fixed across colors so it does not leak `Color*`)
_ROWS, _COLS = np.indices((8, 8))
CHECKERBOARD_PLANE: np.ndarray = ((_ROWS + _COLS) % 2 == 1).astype(np.float16)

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

# Official Lc0 INPUT_CLASSICAL_112_PLANE layout (lc0/src/neural/encoder.cc)
LC0_PLANE_NAMES: tuple[str, ...] = (
    *(
        f"history_{h}_{name}"
        for h in range(8)
        for name in (*V1_PLANE_NAMES[:12], "repetition")
    ),
    "p1_castling_queenside",
    "p1_castling_kingside",
    "p2_castling_queenside",
    "p2_castling_kingside",
    "black_to_move",
    "rule50",
    "unused",
    "all_ones",
)

NUM_PLANES_V1 = len(V1_PLANE_NAMES)    # 38 (Table 3 V1.0 without is960)
NUM_PLANES_V2 = len(V2_PLANE_NAMES)    # 51 (Table 3 V2.0 without is960)
NUM_PLANES_LC0 = len(LC0_PLANE_NAMES)  # 112 (Lc0 classical 112-plane)

assert NUM_PLANES_V1 == 38
assert NUM_PLANES_V2 == 51
assert NUM_PLANES_LC0 == 112

# Sentinel value for an empty square index in compact uint8 storage
EMPTY_SQUARE = 255


def get_num_planes(version: VersionType) -> int:
    if version == "lc0":
        return NUM_PLANES_LC0
    if version == "fx52":
        return 52
    if version == "v1":
        return NUM_PLANES_V1
    if version == "v2":
        return NUM_PLANES_V2
    raise ValueError(
        f"Unknown representation version: {version!r}. Expected 'lc0', 'v2', 'v1', or 'fx52'."
    )


def get_plane_names(version: VersionType) -> tuple[str, ...]:
    if version == "lc0":
        return LC0_PLANE_NAMES
    if version == "fx52":
        return V2_PLANE_NAMES[:36] + ("is960",) + V2_PLANE_NAMES[36:]
    if version == "v1":
        return V1_PLANE_NAMES
    if version == "v2":
        return V2_PLANE_NAMES
    raise ValueError(
        f"Unknown representation version: {version!r}. Expected 'lc0', 'v2', 'v1', or 'fx52'."
    )


def bitboards_to_planes(
    bitboards: np.ndarray,
    dtype: np.dtype | type = np.float16,
) -> np.ndarray:
    """Unpack 1D uint64 bitboards of shape (K,) into planes (K, 8, 8) of `dtype`.

    Bit `sq = rank * 8 + file` maps to `out[:, rank, file]`.
    """
    bb = np.ascontiguousarray(bitboards, dtype="<u8")
    bits = np.unpackbits(bb.view(np.uint8), bitorder="little")
    return bits.reshape(bb.shape[0], 8, 8).astype(dtype)


def scale_no_progress(halfmove_clock: int | float) -> float:
    """Scale FEN halfmove clock [0, 100] -> [-1.0, 1.0] (for FX V1/V2)."""
    return float(np.clip((halfmove_clock / (NO_PROGRESS_MAX * 0.5)) - 1.0, -1.0, 1.0))


def scale_total_moves(fullmove_number: int | float) -> float:
    """Scale UCI fullmove number [0, 200] -> [-1.0, 1.0] (for V1)."""
    return float(np.clip((fullmove_number / (TOTAL_MOVE_MAX * 0.5)) - 1.0, -1.0, 1.0))


def scale_material_diff(diff: np.ndarray) -> np.ndarray:
    """Scale P1 - P2 material difference per piece type into [-1.0, 1.0]."""
    return np.clip(diff.astype(np.float32) / MATERIAL_MAX, -1.0, 1.0)


def scale_material_count(counts: np.ndarray) -> np.ndarray:
    """Scale P1 material count per piece type into [-1.0, 1.0]."""
    return np.clip(2.0 * (counts.astype(np.float32) / MATERIAL_MAX) - 1.0, -1.0, 1.0)


def _orient_bb(bb: int, turn: chess.Color) -> int:
    return bb if turn == chess.WHITE else chess.flip_vertical(bb)


def _popcount(x: int) -> int:
    return x.bit_count() if hasattr(x, "bit_count") else bin(x).count("1")


def has_opposite_color_bishops(board: chess.Board) -> bool:
    """True iff each side has exactly one bishop and they are on opposite colors."""
    w_bishops = int(board.pieces_mask(chess.BISHOP, chess.WHITE))
    b_bishops = int(board.pieces_mask(chess.BISHOP, chess.BLACK))
    if _popcount(w_bishops) != 1 or _popcount(b_bishops) != 1:
        return False
    w_light = bool(w_bishops & chess.BB_LIGHT_SQUARES)
    b_light = bool(b_bishops & chess.BB_LIGHT_SQUARES)
    return w_light != b_light


def board_piece_bitboards_wb(board: chess.Board) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return raw (unoriented) 6-tuples of bitboards `(white_bbs, black_bbs)`."""
    w = tuple(int(board.pieces_mask(pt, chess.WHITE)) for pt in PIECE_TYPES)
    b = tuple(int(board.pieces_mask(pt, chess.BLACK)) for pt in PIECE_TYPES)
    return w, b


def extract_lc0_history(
    board: chess.Board,
    history_states: Sequence[tuple[tuple[int, ...], tuple[int, ...], bool]] | None = None,
) -> tuple[np.ndarray, int]:
    """Extract canonical 8-step Lc0 history bitboards `(8, 12)` and repetition mask `uint8`.

    Args:
        board: Current chess board (provides current side-to-move orientation).
        history_states: Optional sequence of recent `(white_bbs, black_bbs, is_rep)`
            snapshots in chronological order (oldest -> newest, last element = current board).
            When supplied during PGN replay, avoids copying/popping `board` and avoids
            O(ply) repetition scans.

    Returns:
        history_bb: uint64 array of shape `(8, 12)` where `history_bb[0]` is the current
            position and `history_bb[h]` (`h = 1..7`) is `h` plies ago, all oriented to
            current `board.turn` (`[0..5]` = P1 pieces, `[6..11]` = P2 pieces).
        history_reps: uint8 bitmask where bit `h` is 1 iff position `t - h` had occurred
            at least once previously (`repetition_count >= 2`).
    """
    turn = board.turn
    history_bb = np.zeros((8, 12), dtype=np.uint64)
    history_reps = 0

    if history_states is not None:
        n = len(history_states)
        steps = min(8, n)
        for h in range(steps):
            w_bbs, b_bbs, is_rep = history_states[n - 1 - h]
            p1_bbs, p2_bbs = (w_bbs, b_bbs) if turn == chess.WHITE else (b_bbs, w_bbs)
            for i in range(6):
                history_bb[h, i] = _orient_bb(p1_bbs[i], turn)
                history_bb[h, 6 + i] = _orient_bb(p2_bbs[i], turn)
            if is_rep:
                history_reps |= 1 << h
        return history_bb, history_reps

    # Standalone fallback: pop a copy of `board` up to 7 times
    p1 = turn
    p2 = not turn
    b = board.copy(stack=True)
    for h in range(8):
        for i, pt in enumerate(PIECE_TYPES):
            history_bb[h, i] = _orient_bb(int(b.pieces_mask(pt, p1)), turn)
            history_bb[h, 6 + i] = _orient_bb(int(b.pieces_mask(pt, p2)), turn)
        if b.is_repetition(2):
            history_reps |= 1 << h
        if not b.move_stack:
            break
        b.pop()

    return history_bb, history_reps


def extract_raw_features(
    board: chess.Board,
    last_moves: Sequence[chess.Move] | None = None,
    repetition_count: int | None = None,
    history_states: Sequence[tuple[tuple[int, ...], tuple[int, ...], bool]] | None = None,
) -> tuple[
    np.ndarray,
    int,
    int,
    np.ndarray,
    np.ndarray,
    int,
    int,
    int,
    np.ndarray,
    np.ndarray,
]:
    """Extract unified canonical raw features supporting Lc0 (112), FX (51), and V1 (38).

    Returns:
        history_bb: uint64 array of shape `(8, 12)` (history_bb[0] = current board P1+P2)
        history_reps: uint8 bitmask (bit h = repetition>=2 at step t-h)
        ep_sq: uint8 oriented en-passant square in [0, 63], or 255 if none
        last_moves_sq: uint8 array of length 16 (oriented origin/target of last 8 moves)
        checkers_sq: uint8 array of length 2 (oriented checker squares, 255 if empty)
        flags: uint8 bitfield (rep1, rep2, is_white, p1_ck, p1_cq, p2_ck, p2_cq, ocb)
        fullmove_number: uint8 (clipped to 255; TOTAL_MOVE_MAX=200)
        halfmove_clock: uint8 (clipped to 255; NO_PROGRESS_MAX=100)
        p1_mat_count: int8 array of length 5 (P, N, B, R, Q)
        p1_mat_diff: int8 array of length 5 (P1 - P2 for P, N, B, R, Q)
    """
    turn = board.turn
    p1 = turn
    p2 = not turn

    history_bb, history_reps = extract_lc0_history(board, history_states=history_states)

    p1_counts = np.zeros(5, dtype=np.int8)
    p2_counts = np.zeros(5, dtype=np.int8)
    for i in range(5):
        p1_counts[i] = _popcount(int(history_bb[0, i]))
        p2_counts[i] = _popcount(int(history_bb[0, 6 + i]))

    # En-passant square (only if legal en-passant capture is actually possible)
    ep_sq = EMPTY_SQUARE
    if board.ep_square is not None and board.has_legal_en_passant():
        ep_sq = board.ep_square if turn == chess.WHITE else chess.square_mirror(board.ep_square)

    # Last 8 moves (most recent first)
    last_moves_sq = np.full(16, EMPTY_SQUARE, dtype=np.uint8)
    history = board.move_stack if last_moves is None else last_moves
    hist_len = len(history)
    num_hist = min(8, hist_len)
    for k in range(num_hist):
        mv = history[hist_len - 1 - k]
        last_moves_sq[2 * k] = (
            mv.from_square if turn == chess.WHITE else chess.square_mirror(mv.from_square)
        )
        last_moves_sq[2 * k + 1] = (
            mv.to_square if turn == chess.WHITE else chess.square_mirror(mv.to_square)
        )

    # Checkers (at most 2 in legal chess)
    checkers_sq = np.full(2, EMPTY_SQUARE, dtype=np.uint8)
    checkers = board.checkers()
    if checkers:
        for i, sq in enumerate(checkers):
            if i >= 2:
                break
            checkers_sq[i] = sq if turn == chess.WHITE else chess.square_mirror(sq)

    # Repetitions at current ply
    if repetition_count is not None:
        rep_1 = repetition_count >= 2
        rep_2 = repetition_count >= 3
    else:
        rep_1 = bool(history_reps & 1)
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

    fullmove = min(int(board.fullmove_number), 255)
    halfmove = min(int(board.halfmove_clock), 255)
    mat_diff = (p1_counts - p2_counts).astype(np.int8)

    return (
        history_bb,
        history_reps,
        ep_sq,
        last_moves_sq,
        checkers_sq,
        flags,
        fullmove,
        halfmove,
        p1_counts,
        mat_diff,
    )


def decode_lc0_from_raw(
    history_bb: np.ndarray,
    history_reps: int,
    flags: int,
    halfmove_clock: int,
    dtype: np.dtype | type = np.float16,
) -> np.ndarray:
    """Reconstruct exact Lc0 classical (112, 8, 8) tensor from compact raw features.

    Matches official Lc0 `INPUT_CLASSICAL_112_PLANE` (`lc0/src/neural/encoder.cc`):
    - Planes 0..103 : 8 history steps x (6 P1 pieces, 6 P2 pieces, 1 repetition plane)
    - Plane 104     : P1 queenside castling (O-O-O)
    - Plane 105     : P1 kingside castling (O-O)
    - Plane 106     : P2 queenside castling (O-O-O)
    - Plane 107     : P2 kingside castling (O-O)
    - Plane 108     : Black to move (1.0 if Black, 0.0 if White)
    - Plane 109     : Rule-50 halfmove clock normalized as `min(halfmove_clock, 100) / 100.0`
    - Plane 110     : Unused (all 0.0)
    - Plane 111     : All 1.0 (board edge reference)
    """
    out = np.zeros((NUM_PLANES_LC0, 8, 8), dtype=dtype)
    piece_planes = bitboards_to_planes(history_bb.reshape(96), dtype=dtype).reshape(8, 12, 8, 8)
    for h in range(8):
        base = h * 13
        out[base : base + 12] = piece_planes[h]
        if (history_reps >> h) & 1:
            out[base + 12] = 1.0

    # Auxiliary planes 104..111
    if (flags >> 4) & 1:
        out[104] = 1.0  # P1 queenside castling
    if (flags >> 3) & 1:
        out[105] = 1.0  # P1 kingside castling
    if (flags >> 6) & 1:
        out[106] = 1.0  # P2 queenside castling
    if (flags >> 5) & 1:
        out[107] = 1.0  # P2 kingside castling
    if not ((flags >> 2) & 1):
        out[108] = 1.0  # Black to move
    out[109] = min(int(halfmove_clock), 100) / 100.0
    # out[110] remains 0.0 (unused)
    out[111] = 1.0
    return out


def decode_planes_from_raw(
    pieces_bb: np.ndarray,
    ep_sq: int,
    last_moves_sq: np.ndarray,
    checkers_sq: np.ndarray,
    flags: int,
    fullmove_number: int,
    halfmove_clock: int,
    p1_mat_count: np.ndarray,
    p1_mat_diff: np.ndarray,
    version: VersionType = "v2",
    dtype: np.dtype | type = np.float16,
) -> np.ndarray:
    """Reconstruct exact (C, 8, 8) tensor for `v1` (38), `v2` (51), or `fx52` (52)."""
    if version not in ("v1", "v2", "fx52"):
        raise ValueError(
            f"decode_planes_from_raw expects 'v1', 'v2', or 'fx52', got {version!r}. "
            "Use `decode_lc0_from_raw` for 'lc0'."
        )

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
        out = np.zeros((NUM_PLANES_V1, 8, 8), dtype=dtype)
        out[0:12] = bitboards_to_planes(pieces_bb, dtype=dtype)
        out[12] = rep_1
        out[13] = rep_2
        if ep_sq != EMPTY_SQUARE:
            out[14, ep_sq >> 3, ep_sq & 7] = 1.0
        out[15] = is_white
        out[16] = scale_total_moves(fullmove_number)
        out[17] = p1_ck
        out[18] = p1_cq
        out[19] = p2_ck
        out[20] = p2_cq
        out[21] = no_prog
        for k in range(16):
            sq = int(last_moves_sq[k])
            if sq != EMPTY_SQUARE:
                out[22 + k, sq >> 3, sq & 7] = 1.0
        return out

    # version == "v2" (51 planes) or "fx52" (52 planes with zero is960 at index 36)
    v2_bbs = np.empty(14, dtype=np.uint64)
    v2_bbs[:12] = pieces_bb
    v2_bbs[12] = np.bitwise_or.reduce(pieces_bb[0:6])
    v2_bbs[13] = np.bitwise_or.reduce(pieces_bb[6:12])
    spatial = bitboards_to_planes(v2_bbs, dtype=dtype)

    out = np.zeros((NUM_PLANES_V2, 8, 8), dtype=dtype)
    out[0:12] = spatial[0:12]           # P1 & P2 pieces
    out[12] = rep_1
    out[13] = rep_2
    if ep_sq != EMPTY_SQUARE:
        out[14, ep_sq >> 3, ep_sq & 7] = 1.0
    # Color* and Total move count* omitted in V2.0
    out[15] = p1_ck
    out[16] = p1_cq
    out[17] = p2_ck
    out[18] = p2_cq
    out[19] = no_prog
    for k in range(16):
        sq = int(last_moves_sq[k])
        if sq != EMPTY_SQUARE:
            out[20 + k, sq >> 3, sq & 7] = 1.0
    # FX additions (15 planes)
    out[36] = spatial[12]               # P1 piece mask
    out[37] = spatial[13]               # P2 piece mask
    out[38] = CHECKERBOARD_PLANE        # Checkerboard
    mat_diff_scaled = scale_material_diff(p1_mat_diff)
    for i in range(5):
        out[39 + i] = mat_diff_scaled[i]
    out[44] = ocb                       # Opposite color bishops*
    for k in range(2):
        sq = int(checkers_sq[k])
        if sq != EMPTY_SQUARE:
            out[45, sq >> 3, sq & 7] = 1.0
    mat_count_scaled = scale_material_count(p1_mat_count)
    for i in range(5):
        out[46 + i] = mat_count_scaled[i]

    if version == "fx52":
        return np.concatenate(
            (out[:36], np.zeros((1, 8, 8), dtype=dtype), out[36:]),
            axis=0,
        )
    return out


def encode_lc0(
    board: chess.Board,
    dtype: np.dtype | type = np.float16,
    history_states: Sequence[tuple[tuple[int, ...], tuple[int, ...], bool]] | None = None,
) -> np.ndarray:
    """Encode a `chess.Board` directly into Lc0 classical (112, 8, 8) tensor."""
    turn = board.turn
    p1 = turn
    p2 = not turn
    history_bb, history_reps = extract_lc0_history(board, history_states=history_states)
    flags = (
        (int(turn == chess.WHITE) << 2)
        | (int(board.has_kingside_castling_rights(p1)) << 3)
        | (int(board.has_queenside_castling_rights(p1)) << 4)
        | (int(board.has_kingside_castling_rights(p2)) << 5)
        | (int(board.has_queenside_castling_rights(p2)) << 6)
    )
    return decode_lc0_from_raw(
        history_bb=history_bb,
        history_reps=history_reps,
        flags=flags,
        halfmove_clock=int(board.halfmove_clock),
        dtype=dtype,
    )


def encode_board(
    board: chess.Board,
    version: VersionType = "v2",
    last_moves: Sequence[chess.Move] | None = None,
    repetition_count: int | None = None,
    dtype: np.dtype | type = np.float16,
) -> np.ndarray:
    """Encode a `chess.Board` directly into `(C, 8, 8)` tensor (`lc0`=112, `v2`=51, `v1`=38)."""
    if version == "lc0":
        return encode_lc0(board, dtype=dtype)
    (
        history_bb,
        _history_reps,
        ep_sq,
        last_moves_sq,
        checkers_sq,
        flags,
        fullmove,
        halfmove,
        p1_counts,
        mat_diff,
    ) = extract_raw_features(
        board, last_moves=last_moves, repetition_count=repetition_count
    )
    return decode_planes_from_raw(
        pieces_bb=history_bb[0],
        ep_sq=ep_sq,
        last_moves_sq=last_moves_sq,
        checkers_sq=checkers_sq,
        flags=flags,
        fullmove_number=fullmove,
        halfmove_clock=halfmove,
        p1_mat_count=p1_counts,
        p1_mat_diff=mat_diff,
        version=version,
        dtype=dtype,
    )
