"""1-to-1 Parity Test: C++ codec.hpp vs Python Reference Encoder (`src/chessnet/encoding/`).

Tests 50 diverse FEN positions (openings, middlegames, endgames, White/Black to move,
castling, legal/illegal en passant, promotions, underpromotions, checks) plus a
multi-move history sequence with repetitions and a 1-visit MCTS sanity check.
"""

from __future__ import annotations

import sys
from pathlib import Path

import chess
import numpy as np
import pytest

_SELFPLAY_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _SELFPLAY_ROOT.parent
if str(_SELFPLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(_SELFPLAY_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import mcts_cpp  # noqa: E402
from chessnet.encoding import planes as py_planes  # noqa: E402
from chessnet.encoding import policy_map as py_policy_map  # noqa: E402

DIVERSE_FENS: list[str] = [
    # 1-10: Start & openings (White & Black)
    chess.STARTING_FEN,
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
    "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5",
    "r2qkb1r/pp1bpppp/2np1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 2 6",
    "rnbqk2r/ppp1bppp/4pn2/3p4/2PP4/5NP1/PP2PPBP/RNBQK2R b KQkq - 2 5",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 6 8",
    # 11-20: Legal & illegal en passant + partial castling
    "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",  # Legal EP d6
    "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 2",  # Legal EP e3
    "4k3/8/8/2K1Pp1r/8/8/8/8 w - f6 0 1",  # Pinned horizontal EP (illegal EP!)
    "4k3/8/8/8/4pP2/8/8/4R1K1 b - f3 0 1",  # Illegal EP due to pin or check? Wait: Re1 doesn't pin e4-f3, let's include both
    "r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQ - 4 5",
    "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 12 20",
    "r3k2r/8/8/8/8/8/8/R3K2R b Qk - 15 21",
    "r3k2r/8/8/8/8/8/8/R3K2R w - - 50 40",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 99 60",  # halfmove=99
    "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 100 61",  # halfmove=100
    # 21-30: Promotions & underpromotions
    "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "1n1rk3/2P5/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/p7/4K3 b - - 0 1",
    "4k3/8/8/8/8/8/6p1/4K2N b - - 0 1",
    "3qk3/4P3/8/8/8/8/3p4/4K3 w - - 0 1",
    "3qk3/4P3/8/8/8/8/3p4/4K3 b - - 0 1",
    "r3k2r/1P4P1/8/8/8/8/1p4p1/R3K2R w KQkq - 0 1",
    "r3k2r/1P4P1/8/8/8/8/1p4p1/R3K2R b KQkq - 0 1",
    "7k/P6P/8/8/8/8/p6p/7K w - - 0 1",
    # 31-40: Checks, double checks, opposite-color bishops, extra promoted pieces
    "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1",  # Single check
    "4k3/8/8/1B6/8/8/4R3/4K3 b - - 0 1",  # Double check
    "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",  # White in check
    "4k3/8/8/2b5/8/8/4r3/4K3 w - - 0 1",  # White in double check
    "4k3/8/4b3/8/8/2B5/8/4K3 w - - 0 1",  # Opposite-color bishops (light vs dark)
    "4k3/8/3b4/8/8/2B5/8/4K3 b - - 0 1",  # Same-color bishops
    "2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1",
    "qqq1k3/8/8/8/8/8/8/QQQ1K3 w - - 0 1",  # >2 queens stress test for material clamp
    "nnn1k3/rrrr4/8/8/8/8/RRRR4/NNN1K3 b - - 0 1",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    # 41-50: Complex middlegames & endgames
    "r2q1rk1/1p1nbppp/p2pbn2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR1B1R w - - 0 11",
    "2r2rk1/1p1b1ppp/pq1p1n2/4p3/4P3/1NN1B3/PPP1QPPP/R4RK1 b - - 2 14",
    "6k1/5ppp/4p3/3pP3/3P4/4P3/5PPP/6K1 w - - 0 30",
    "8/5pk1/6p1/8/3K4/8/5PP1/8 b - - 1 40",
    "8/8/4kpp1/3p4/3P4/4KPP1/8/8 w - - 0 45",
    "2r3k1/5ppp/p3p3/1p6/3N4/P3P3/1P3PPP/2R3K1 w - - 0 25",
    "r4rk1/pp1n1ppp/2p1pn2/q7/2BP4/2N1PN2/PP3PPP/R2Q1RK1 b - - 1 11",
    "r1b2rk1/ppq1bppp/2n1pn2/2pp4/3P4/2NBPN2/PPQ2PPP/R1B2RK1 w - - 4 9",
    "3r2k1/p4ppp/1p6/3p4/3P4/1P6/P4PPP/3R2K1 b - - 0 28",
    "8/2P5/8/8/8/5k2/8/4K3 w - - 0 55",
]

assert len(DIVERSE_FENS) == 50


def test_metadata_getters():
    assert mcts_cpp.get_num_planes() == py_planes.NUM_PLANES_V2 == 51
    assert mcts_cpp.get_action_size() == py_policy_map.POLICY_SIZE == 4672
    assert mcts_cpp.get_history_len() == 8
    assert mcts_cpp.get_input_dtype() == "float32"
    assert mcts_cpp.get_use_perspective_flip() is True


@pytest.mark.parametrize("fen", DIVERSE_FENS)
def test_board_encoding_parity_50_fens(fen: str):
    board = chess.Board(fen)
    expected = py_planes.encode_board(board, version="v2", dtype=np.float32)
    actual = mcts_cpp.encode_fen(fen)
    assert actual.shape == expected.shape == (51, 8, 8)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("fen", DIVERSE_FENS)
def test_move_codec_parity_50_fens(fen: str):
    board = chess.Board(fen)
    cpp_legal_ids = mcts_cpp.get_legal_action_ids(fen)
    py_legal_ids = [py_policy_map.encode_move(m, board.turn) for m in board.legal_moves]

    assert sorted(cpp_legal_ids) == sorted(py_legal_ids)
    assert len(set(cpp_legal_ids)) == len(list(board.legal_moves))

    for move in board.legal_moves:
        uci = move.uci()
        py_id = py_policy_map.encode_move(move, board.turn)
        cpp_id = mcts_cpp.encode_uci_move(fen, uci)
        assert cpp_id == py_id
        assert mcts_cpp.decode_action_to_uci(fen, cpp_id) == uci
        assert py_policy_map.decode_move(cpp_id, board) == move


def test_history_and_repetition_parity():
    """Verify last-8-moves (including castling & EP) and repetition planes match Python."""
    uci_sequence = [
        "e2e4", "e7e5",
        "g1f3", "b8c6",
        "f1c4", "g8f6",
        "e1g1",  # White kingside castling
        "f8e7",
        "f1e1", "e8g8",  # Black kingside castling
        "d2d4", "d7d5",
        "e4d5", "f6d5",
        "c2c3", "d5b6",
        # Trigger repetition by shuffling rooks/kings
        "e1f1", "g8h8",
        "f1e1", "h8g8",
    ]
    board = chess.Board()
    played: list[str] = []
    for uci in uci_sequence:
        board.push_uci(uci)
        played.append(uci)
        expected = py_planes.encode_board(board, version="v2", dtype=np.float32)
        actual = mcts_cpp.encode_fen_with_history(chess.STARTING_FEN, played)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_one_visit_mcts_sanity():
    """1-visit MCTS sanity check: root expands and commits a valid move cleanly."""
    cfg = mcts_cpp.EngineConfig()
    cfg.num_games = 2
    cfg.n_full = 1
    cfg.n_fast = 1
    cfg.p_full = 1.0
    cfg.dirichlet_eps = 0.0
    cfg.enable_forced_playouts = False
    cfg.enable_policy_pruning = False
    engine = mcts_cpp.SelfPlayEngine(cfg)

    c = mcts_cpp.get_num_planes()
    a = mcts_cpp.get_action_size()
    in_buf = np.zeros((2, c, 8, 8), dtype=np.float32)
    pol_buf = np.zeros((2, a), dtype=np.float32)
    val_buf = np.zeros((2,), dtype=np.float32)

    bsz = engine.select_batch(in_buf)
    assert bsz == 2
    # Verify selected input planes match starting position
    expected_start = py_planes.encode_board(chess.Board(), version="v2", dtype=np.float32)
    np.testing.assert_allclose(in_buf[0], expected_start, rtol=1e-6, atol=1e-6)

    engine.expand_and_backup_batch(bsz, pol_buf, val_buf)
    stats = engine.get_stats()
    assert stats["total_moves_played"] == 2
    assert stats["total_nn_evals"] == 2
