"""Unit tests for Table 3 V1 (38 planes) and V2 (51 planes) board encoding (no is960)."""

import chess
import numpy as np

from chessnet.encoding.planes import (
    NUM_PLANES_V1,
    NUM_PLANES_V2,
    V1_PLANE_NAMES,
    V2_PLANE_NAMES,
    encode_board,
    has_opposite_color_bishops,
)


def test_plane_counts_and_is960_omitted() -> None:
    assert NUM_PLANES_V1 == 38
    assert NUM_PLANES_V2 == 51
    assert "is960" not in V1_PLANE_NAMES
    assert "is960" not in V2_PLANE_NAMES
    assert "color" in V1_PLANE_NAMES
    assert "total_move_count" in V1_PLANE_NAMES
    assert "color" not in V2_PLANE_NAMES
    assert "total_move_count" not in V2_PLANE_NAMES


def test_shapes_and_value_bounds() -> None:
    board = chess.Board()
    v1 = encode_board(board, version="v1")
    v2 = encode_board(board, version="v2")

    assert v1.shape == (38, 8, 8)
    assert v2.shape == (51, 8, 8)
    assert v1.dtype == np.float16
    assert v2.dtype == np.float16
    assert np.all(np.isfinite(v1)) and v1.min() >= -1.0 and v1.max() <= 1.0
    assert np.all(np.isfinite(v2)) and v2.min() >= -1.0 and v2.max() <= 1.0


def test_mirror_invariance_v2_and_color_difference_v1() -> None:
    """In canonical representation, board and board.mirror() must have IDENTICAL V2 planes,
    and differ ONLY in the `color` plane for V1."""
    w_board = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 12 25")
    b_board = w_board.mirror()

    w_v2 = encode_board(w_board, version="v2")
    b_v2 = encode_board(b_board, version="v2")
    np.testing.assert_allclose(w_v2, b_v2, atol=1e-6)

    w_v1 = encode_board(w_board, version="v1")
    b_v1 = encode_board(b_board, version="v1")
    color_idx = V1_PLANE_NAMES.index("color")
    assert np.all(w_v1[color_idx] == 1.0)
    assert np.all(b_v1[color_idx] == 0.0)
    for i in range(NUM_PLANES_V1):
        if i != color_idx:
            np.testing.assert_allclose(w_v1[i], b_v1[i], atol=1e-6)


def test_fx_piece_masks_checkerboard_and_material() -> None:
    board = chess.Board()
    v2 = encode_board(board, version="v2")

    p1_mask_idx = V2_PLANE_NAMES.index("p1_piece_mask")
    p2_mask_idx = V2_PLANE_NAMES.index("p2_piece_mask")
    cb_idx = V2_PLANE_NAMES.index("checkerboard")

    # Grouped masks must equal sum of individual piece planes
    np.testing.assert_array_equal(v2[p1_mask_idx], v2[0:6].sum(axis=0))
    np.testing.assert_array_equal(v2[p2_mask_idx], v2[6:12].sum(axis=0))
    assert v2[p1_mask_idx].sum() == 16.0
    assert v2[p2_mask_idx].sum() == 16.0

    # Checkerboard has 32 light squares alternating
    assert v2[cb_idx].sum() == 32.0
    assert v2[cb_idx, 0, 0] == 0.0
    assert v2[cb_idx, 0, 1] == 1.0

    # Starting position has 0 material difference across all 5 piece types
    for name in ("p1_pawn_diff", "p1_knight_diff", "p1_bishop_diff", "p1_rook_diff", "p1_queen_diff"):
        idx = V2_PLANE_NAMES.index(name)
        assert np.all(v2[idx] == 0.0)


def test_opposite_color_bishops_from_paper_table11() -> None:
    # Paper Fig 7 (N. Miller vs. A. Saidy, 1971): opposite-color bishops
    miller = chess.Board("8/3k4/8/2pK4/8/4b1p1/8/5B2 w - - 0 56")
    assert has_opposite_color_bishops(miller)
    v2_m = encode_board(miller, version="v2")
    ocb_idx = V2_PLANE_NAMES.index("opposite_color_bishops")
    assert np.all(v2_m[ocb_idx] == 1.0)

    # Paper Fig 8 (Kotov vs. Botvinnik, 1955): opposite-color bishops
    kotov = chess.Board("8/8/4b1p1/2Bp3p/5P1P/1pK1Pk2/8/8 b - - 0 56")
    assert has_opposite_color_bishops(kotov)

    # Same-color bishops -> False (f1 is light, c4 is light)
    same_color = chess.Board("4k3/8/8/8/2b5/8/8/4KB2 w - - 0 1")
    assert not has_opposite_color_bishops(same_color)
    v2_s = encode_board(same_color, version="v2")
    assert np.all(v2_s[ocb_idx] == 0.0)

    # Starting position (2 bishops each) -> False
    assert not has_opposite_color_bishops(chess.Board())


def test_checkers_en_passant_repetitions_and_last_moves() -> None:
    # Double check on Black king at e8 by White rook e1 and bishop b5
    chk_board = chess.Board("4k3/8/8/1B6/8/8/8/4R2K b - - 0 1")
    v2 = encode_board(chk_board, version="v2")
    chk_idx = V2_PLANE_NAMES.index("checkers")
    assert v2[chk_idx].sum() == 2.0
    # Black to move -> vertically mirrored: e1 (rank 0, file 4) -> (7, 4), b5 (rank 4, file 1) -> (3, 1)
    assert v2[chk_idx, 7, 4] == 1.0
    assert v2[chk_idx, 3, 1] == 1.0

    # En-passant: legal vs pseudo-legal (no adjacent pawn)
    board_ep = chess.Board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        board_ep.push_uci(uci)
    v2_ep = encode_board(board_ep, version="v2")
    ep_idx = V2_PLANE_NAMES.index("en_passant")
    # d6 is rank 5, file 3
    assert v2_ep[ep_idx].sum() == 1.0
    assert v2_ep[ep_idx, 5, 3] == 1.0

    # Last move 1 must be d7 -> d5 (rank 6 file 3 -> rank 4 file 3)
    m1_o = V2_PLANE_NAMES.index("last_move_1_origin")
    m1_t = V2_PLANE_NAMES.index("last_move_1_target")
    assert v2_ep[m1_o, 6, 3] == 1.0 and v2_ep[m1_t, 4, 3] == 1.0

    # After 1. e4 (no black pawn on d4/f4), en-passant plane must be 0
    board_no_ep = chess.Board()
    board_no_ep.push_uci("e2e4")
    v2_no_ep = encode_board(board_no_ep, version="v2")
    assert v2_no_ep[ep_idx].sum() == 0.0

    # Repetitions: Nf3 Nf6 Ng1 Ng8 -> 1st repetition; repeat -> 2nd repetition
    rep_board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        rep_board.push_uci(uci)
    v2_r1 = encode_board(rep_board, version="v2")
    assert np.all(v2_r1[V2_PLANE_NAMES.index("rep_1")] == 1.0)
    assert np.all(v2_r1[V2_PLANE_NAMES.index("rep_2")] == 0.0)
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        rep_board.push_uci(uci)
    v2_r2 = encode_board(rep_board, version="v2")
    assert np.all(v2_r2[V2_PLANE_NAMES.index("rep_1")] == 1.0)
    assert np.all(v2_r2[V2_PLANE_NAMES.index("rep_2")] == 1.0)
