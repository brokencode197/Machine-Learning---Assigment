"""End-to-end tests for KingBase PGN preprocessing, compact storage, and Dataset loading."""

from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest

from chessnet.data.dataset import ChessNumpyDataset
from chessnet.data.preprocess import extract_game_records, preprocess_pgn_dir
from chessnet.data.storage import decode_record, load_meta
from chessnet.encoding.planes import encode_board
from chessnet.encoding.policy_map import POLICY_SIZE, encode_move


def test_storage_roundtrip_matches_direct_encode() -> None:
    """Compact 259-byte storage + decode must match direct `encode_board` bit-for-bit."""
    pgn_path = Path("KingBaseLite2019-A80-A99.pgn")
    if not pgn_path.exists():
        pytest.skip("KingBaseLite2019-A80-A99.pgn not present")

    with pgn_path.open("r", encoding="latin-1", errors="replace") as f:
        game = chess.pgn.read_game(f)
    assert game is not None

    records = extract_game_records(game, white_wdl=0, min_plies=10)
    assert records is not None

    board = game.board()
    moves = list(game.mainline_moves())
    assert len(records) == len(moves)

    for idx, move in enumerate(moves):
        for version in ("v1", "v2"):
            direct = encode_board(board, version=version)
            decoded = decode_record(records[idx], version=version)
            np.testing.assert_allclose(decoded["planes"], direct, atol=1e-6)
            assert decoded["policy"] == encode_move(move, board.turn)
            expected_wdl = 0 if board.turn == chess.WHITE else 2
            assert decoded["wdl"] == expected_wdl
            assert decoded["value"] == float(expected_wdl - 1)
        board.push(move)


def test_preprocess_balanced_across_all_15_kingbase_files(tmp_path: Path) -> None:
    pgn_dir = Path(".")
    pgn_files = sorted(pgn_dir.glob("KingBaseLite2019-*.pgn"))
    if len(pgn_files) == 0:
        pytest.skip("KingBaseLite2019 PGN files not present")

    out_dir = tmp_path / "processed"
    stats = preprocess_pgn_dir(
        pgn_dir=pgn_dir,
        out_dir=out_dir,
        pattern="KingBaseLite2019-*.pgn",
        max_games=60,
        min_elo=2200,
        min_plies=10,
        train_ratio=0.70,
        val_ratio=0.15,
        seed=123,
        show_progress=False,
    )

    assert stats.games_kept == 60
    # Every ECO file must be represented
    assert len(stats.per_file_games) == len(pgn_files)
    assert all(count >= 1 for count in stats.per_file_games.values())

    meta = load_meta(out_dir)
    assert meta["omits_is960"] is False
    assert meta["num_planes"] == {"v1": 38, "v2": 51, "fx52":52, "lc0":112}

    for split in ("train", "val", "test"):
        ds_v1 = ChessNumpyDataset(out_dir, split=split, version="v1")
        ds_v2 = ChessNumpyDataset(out_dir, split=split, version="v2")
        assert len(ds_v1) == len(ds_v2) == meta["stats"]["splits"][split]["positions"]
        if len(ds_v1) > 0:
            s1 = ds_v1[0]
            s2 = ds_v2[0]
            assert s1["planes"].shape == (38, 8, 8)
            assert s2["planes"].shape == (51, 8, 8)
            assert s1["planes"].dtype == np.float16
            assert s2["planes"].dtype == np.float16
            assert s1["policy"] == s2["policy"]
            assert 0 <= s1["policy"] < POLICY_SIZE
            assert s1["wdl"] in (0, 1, 2)
            assert s1["value"] == float(s1["wdl"] - 1)
            assert s1["plies_left"] > 0.0

    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from chessnet.data.dataset import ChessDataset

    tds = ChessDataset(out_dir, split="train", version="v2")
    tsample = tds[0]
    assert tsample["planes"].shape == (51, 8, 8)
    assert tsample["planes"].dtype == torch.float16
    assert tsample["value"].dtype == torch.float16
    assert tsample["plies_left"].dtype == torch.float16
    assert tsample["policy"].dtype == torch.int64
    assert tsample["wdl"].dtype == torch.int64

    # Verify batch dtypes plug directly into PyTorch CrossEntropy & MSE losses without casting
    batch = next(iter(DataLoader(tds, batch_size=8, shuffle=False)))
    b = batch["planes"].shape[0]
    policy_loss = F.cross_entropy(torch.randn(b, POLICY_SIZE, dtype=torch.float16), batch["policy"])
    wdl_loss = F.cross_entropy(torch.randn(b, 3, dtype=torch.float16), batch["wdl"])
    value_loss = F.mse_loss(torch.randn(b, dtype=torch.float16), batch["value"])
    ply_loss = F.mse_loss(torch.randn(b, dtype=torch.float16), batch["plies_left"])
    for loss in (policy_loss, wdl_loss, value_loss, ply_loss):
        assert torch.isfinite(loss)
