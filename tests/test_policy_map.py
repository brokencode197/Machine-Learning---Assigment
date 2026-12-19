"""Unit tests for AlphaZero 4672 canonical policy move encoding."""

from pathlib import Path

import chess
import chess.pgn
import pytest

from chessnet.encoding.policy_map import (
    POLICY_SIZE,
    decode_move,
    encode_move,
    legal_move_mask,
)


def _assert_all_legal_roundtrip(board: chess.Board) -> None:
    seen: set[int] = set()
    legal = list(board.legal_moves)
    for move in legal:
        idx = encode_move(move, board.turn)
        assert 0 <= idx < POLICY_SIZE
        assert idx not in seen, f"Collision on index {idx} for move {move} on {board.fen()}"
        seen.add(idx)
        decoded = decode_move(idx, board)
        assert decoded == move, f"Roundtrip failed: {move} -> {idx} -> {decoded} ({board.fen()})"

    mask = legal_move_mask(board)
    assert mask.shape == (POLICY_SIZE,)
    assert int(mask.sum()) == len(legal)


@pytest.mark.parametrize(
    "fen",
    [
        # Starting position
        chess.STARTING_FEN,
        # Both sides can castle kingside and queenside
        "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8",
        "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b KQkq - 0 8",
        # En-passant for White and Black
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
        # White pawn promotions: left capture, straight, right capture (Q, R, B, N)
        "1n1n4/2P5/8/8/8/8/4k3/4K3 w - - 0 1",
        # Black pawn promotions: left capture, straight, right capture (Q, R, B, N)
        "4k3/4K3/8/8/8/8/2p5/1N1N4 b - - 0 1",
        # Complex middle-game (Kiwipete perft benchmark position)
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    ],
)
def test_special_positions_roundtrip(fen: str) -> None:
    board = chess.Board(fen)
    _assert_all_legal_roundtrip(board)


def test_mirror_symmetry_same_policy_index() -> None:
    """A move for White and its mirrored move for Black must share the exact same index."""
    w_board = chess.Board("1n1n4/2P5/8/8/8/8/4k3/4K3 w - - 0 1")
    b_board = w_board.mirror()

    for w_move in w_board.legal_moves:
        b_move = chess.Move(
            chess.square_mirror(w_move.from_square),
            chess.square_mirror(w_move.to_square),
            promotion=w_move.promotion,
        )
        assert b_move in b_board.legal_moves
        assert encode_move(w_move, chess.WHITE) == encode_move(b_move, chess.BLACK)


def test_policy_head_flatten_order_compatibility() -> None:
    """Verify `square_index * 73 + move_plane` matches ChessNet.policy permute+reshape."""
    torch = pytest.importorskip("torch")
    # Build a synthetic (1, 73, 8, 8) tensor where channel p at (rank, file) holds unique value
    grid = torch.zeros((1, 73, 8, 8), dtype=torch.int64)
    for rank in range(8):
        for file in range(8):
            sq = rank * 8 + file
            for plane in range(73):
                grid[0, plane, rank, file] = sq * 73 + plane

    flat = grid.permute(0, 2, 3, 1).reshape(1, POLICY_SIZE)
    expected = torch.arange(POLICY_SIZE, dtype=torch.int64).unsqueeze(0)
    assert torch.equal(flat, expected)


def test_real_kingbase_games_roundtrip() -> None:
    """Roundtrip every legal move across 15 real KingBase games."""
    pgn_path = Path("KingBaseLite2019-A80-A99.pgn")
    if not pgn_path.exists():
        pytest.skip("KingBaseLite2019-A80-A99.pgn not present")

    with pgn_path.open("r", encoding="latin-1", errors="replace") as f:
        for _ in range(15):
            game = chess.pgn.read_game(f)
            assert game is not None
            board = game.board()
            for move in game.mainline_moves():
                _assert_all_legal_roundtrip(board)
                board.push(move)
