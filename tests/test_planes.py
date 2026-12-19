"""Unit tests for Lc0 (112 planes) and FX V1/V2 (38/51 planes) board encoders."""

import chess
import numpy as np

from chessnet.encoding.planes import (
    LC0_PLANE_NAMES,
    NUM_PLANES_LC0,
    NUM_PLANES_V1,
    NUM_PLANES_V2,
    V1_PLANE_NAMES,
    V2_PLANE_NAMES,
    encode_board,
    encode_lc0,
    has_opposite_color_bishops,
)


def test_plane_counts_and_is960_omitted() -> None:
    assert NUM_PLANES_V1 == 38
    assert NUM_PLANES_V2 == 51
    assert NUM_PLANES_LC0 == 112
    assert len(LC0_PLANE_NAMES) == 112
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
    lc0 = encode_board(board, version="lc0")

    assert v1.shape == (38, 8, 8) and v1.dtype == np.float16
    assert v2.shape == (51, 8, 8) and v2.dtype == np.float16
    assert lc0.shape == (112, 8, 8) and lc0.dtype == np.float16

    for arr in (v1, v2, lc0):
        assert np.all(np.isfinite(arr))
        assert arr.min() >= -1.0 and arr.max() <= 1.0


def test_lc0_112_plane_order_history_and_auxiliary() -> None:
    """Verify official Lc0 INPUT_CLASSICAL_112_PLANE layout, history, and aux planes."""
    board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):  # returns to starting pos (rep=2)
        board.push_uci(uci)
    board.push_uci("e2e4")  # now Black to move, halfmove_clock=0, 5 moves in stack

    x = encode_lc0(board)
    assert x.shape == (112, 8, 8)

    # Current step (h=0) is Black to move -> vertically mirrored
    # White's e4 pawn (rank 3, file 4) mirrors to rank 4, file 4 in P2 pawn plane (index 6)
    assert x[6, 4, 4] == 1.0
    assert x[6, 6, 4] == 0.0  # e2 is empty now

    # Step h=1 (just before e2e4): was the repeated starting position -> repetition plane (1*13+12=25) == 1
    assert np.all(x[25] == 1.0)
    assert x[13 + 6, 6, 4] == 1.0  # White's pawn was still on e2 (mirrored rank 6, file 4)

    # Missing history beyond 5 moves (h=6, h=7) must be zero-filled
    assert np.all(x[6 * 13 : 8 * 13] == 0.0)

    # Castling planes 104..107: [P1 Q-side, P1 K-side, P2 Q-side, P2 K-side] (all True here)
    for idx in (104, 105, 106, 107):
        assert np.all(x[idx] == 1.0)

    # Plane 108: black_to_move == 1.0 (Black to move)
    assert np.all(x[108] == 1.0)
    # Plane 109: rule50 == 0.0 (e2e4 reset halfmove_clock)
    assert np.all(x[109] == 0.0)
    # Plane 110: unused == 0.0; Plane 111: all_ones == 1.0
    assert np.all(x[110] == 0.0)
    assert np.all(x[111] == 1.0)

    # Verify asymmetric castling order + rule50 scaling
    asym = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 37 20")
    xa = encode_lc0(asym)
    assert np.all(xa[104] == 0.0)  # White queenside = False
    assert np.all(xa[105] == 1.0)  # White kingside = True
    assert np.all(xa[106] == 1.0)  # Black queenside = True
    assert np.all(xa[107] == 0.0)  # Black kingside = False
    assert np.all(xa[108] == 0.0)  # White to move
    assert np.allclose(xa[109], 0.37, atol=1e-3)


def test_lc0_and_fx51_share_exact_board_coordinates() -> None:
    """Lc0 planes 0..11 and FX V2 planes 0..11 must be identical for both White and Black."""
    for fen in (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 12 25",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 12 25",
    ):
        board = chess.Board(fen)
        x_lc0 = encode_board(board, version="lc0")
        x_v2 = encode_board(board, version="v2")
        np.testing.assert_array_equal(x_lc0[:12], x_v2[:12])


def test_mirror_invariance_v2_and_color_difference_v1_lc0() -> None:
    """In canonical representation, board and board.mirror() must have IDENTICAL V2 planes,
    and differ ONLY in the color plane for V1 and plane 108 for Lc0."""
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

    w_lc0 = encode_board(w_board, version="lc0")
    b_lc0 = encode_board(b_board, version="lc0")
    assert np.all(w_lc0[108] == 0.0) and np.all(b_lc0[108] == 1.0)
    for i in range(NUM_PLANES_LC0):
        if i != 108:
            np.testing.assert_allclose(w_lc0[i], b_lc0[i], atol=1e-6)


def test_fx_piece_masks_checkerboard_and_material() -> None:
    board = chess.Board()
    v2 = encode_board(board, version="v2")

    p1_mask_idx = V2_PLANE_NAMES.index("p1_piece_mask")
    p2_mask_idx = V2_PLANE_NAMES.index("p2_piece_mask")
    cb_idx = V2_PLANE_NAMES.index("checkerboard")

    np.testing.assert_array_equal(v2[p1_mask_idx], v2[0:6].sum(axis=0))
    np.testing.assert_array_equal(v2[p2_mask_idx], v2[6:12].sum(axis=0))
    assert v2[p1_mask_idx].sum() == 16.0
    assert v2[p2_mask_idx].sum() == 16.0

    assert v2[cb_idx].sum() == 32.0
    assert v2[cb_idx, 0, 0] == 0.0
    assert v2[cb_idx, 0, 1] == 1.0

    for name in ("p1_pawn_diff", "p1_knight_diff", "p1_bishop_diff", "p1_rook_diff", "p1_queen_diff"):
        idx = V2_PLANE_NAMES.index(name)
        assert np.all(v2[idx] == 0.0)


def test_opposite_color_bishops_from_paper_table11() -> None:
    miller = chess.Board("8/3k4/8/2pK4/8/4b1p1/8/5B2 w - - 0 56")
    assert has_opposite_color_bishops(miller)
    v2_m = encode_board(miller, version="v2")
    ocb_idx = V2_PLANE_NAMES.index("opposite_color_bishops")
    assert np.all(v2_m[ocb_idx] == 1.0)

    kotov = chess.Board("8/8/4b1p1/2Bp3p/5P1P/1pK1Pk2/8/8 b - - 0 56")
    assert has_opposite_color_bishops(kotov)

    same_color = chess.Board("4k3/8/8/8/2b5/8/8/4KB2 w - - 0 1")
    assert not has_opposite_color_bishops(same_color)
    v2_s = encode_board(same_color, version="v2")
    assert np.all(v2_s[ocb_idx] == 0.0)

    assert not has_opposite_color_bishops(chess.Board())


def test_checkers_en_passant_repetitions_and_last_moves() -> None:
    chk_board = chess.Board("4k3/8/8/1B6/8/8/8/4R2K b - - 0 1")
    v2 = encode_board(chk_board, version="v2")
    chk_idx = V2_PLANE_NAMES.index("checkers")
    assert v2[chk_idx].sum() == 2.0
    assert v2[chk_idx, 7, 4] == 1.0
    assert v2[chk_idx, 3, 1] == 1.0

    board_ep = chess.Board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        board_ep.push_uci(uci)
    v2_ep = encode_board(board_ep, version="v2")
    ep_idx = V2_PLANE_NAMES.index("en_passant")
    assert v2_ep[ep_idx].sum() == 1.0
    assert v2_ep[ep_idx, 5, 3] == 1.0

    m1_o = V2_PLANE_NAMES.index("last_move_1_origin")
    m1_t = V2_PLANE_NAMES.index("last_move_1_target")
    assert v2_ep[m1_o, 6, 3] == 1.0 and v2_ep[m1_t, 4, 3] == 1.0

    board_no_ep = chess.Board()
    board_no_ep.push_uci("e2e4")
    v2_no_ep = encode_board(board_no_ep, version="v2")
    assert v2_no_ep[ep_idx].sum() == 0.0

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
