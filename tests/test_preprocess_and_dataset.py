"""End-to-end tests covering all items in README_DATA.md Section 9 Testing Checklist."""

from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest

from chessnet.data.dataset import ChessNumpyDataset
from chessnet.data.preprocess import (
    _check_headers,
    extract_game_samples,
    preprocess_pgn_dir,
)
from chessnet.data.storage import (
    RECORD_DTYPE,
    STORAGE_FORMAT,
    decode_record,
    discover_split_shards,
    load_meta,
)
from chessnet.encoding.planes import encode_board
from chessnet.encoding.policy_map import (
    POLICY_MAPPING_VERSION,
    POLICY_SIZE,
    encode_move,
    legal_move_mask,
)


def test_classical_filter_rejects_fast_and_variants() -> None:
    base = {
        "Event": "4. IIFL Wealth Mumbai Op",
        "Site": "Mumbai IND",
        "Result": "1-0",
        "WhiteElo": "2400",
        "BlackElo": "2410",
    }
    assert _check_headers(base, min_elo=2200, classical_only=True) == (2, None)

    for bad_event in (
        "World Blitz 2018",
        "World Rapid Women 2018",
        "Titled Tuesday Bullet",
        "FIDE Chess960 Championship",
        "Online Armageddon Match",
    ):
        h = {**base, "Event": bad_event}
        assert _check_headers(h, min_elo=2200, classical_only=True) == (None, "non_classical")

    # Fast TimeControl (e.g. 180+2 blitz = 260s < 1500s) rejected; classical (5400+30 = 6600s) kept
    assert _check_headers({**base, "TimeControl": "180+2"}, min_elo=2200, classical_only=True) == (
        None,
        "non_classical",
    )
    assert _check_headers({**base, "TimeControl": "600+0"}, min_elo=2200, classical_only=True) == (
        None,
        "non_classical",
    )
    assert _check_headers({**base, "TimeControl": "5400+30"}, min_elo=2200, classical_only=True) == (
        2,
        None,
    )
    assert _check_headers({**base, "Result": "*"}, min_elo=2200) == (None, "result")
    assert _check_headers({**base, "Variant": "Chess960"}, min_elo=2200) == (None, "variant")
    assert _check_headers({**base, "FEN": chess.STARTING_FEN}, min_elo=2200) == (None, "variant")


def test_storage_roundtrip_lc0_v2_and_legal_mask() -> None:
    """Compact 806B record + CSR legal mask must round-trip losslessly for lc0 & v2."""
    pgn_path = Path("KingBaseLite2019-A80-A99.pgn")
    if not pgn_path.exists():
        pytest.skip("KingBaseLite2019-A80-A99.pgn not present")

    with pgn_path.open("r", encoding="latin-1", errors="replace") as f:
        game = chess.pgn.read_game(f)
    assert game is not None

    res = extract_game_samples(game, white_wdl=0, min_plies=10)
    assert res is not None
    records, legal_lists, game_hash = res
    assert len(game_hash) == 16

    board = game.board()
    moves = list(game.mainline_moves())
    total_plies = len(moves)
    assert len(records) == total_plies

    for idx, move in enumerate(moves):
        expected_mask = legal_move_mask(board)
        expected_policy = encode_move(move, board.turn)
        assert expected_mask[expected_policy]

        for version in ("lc0", "v2", "v1"):
            direct = encode_board(board, version=version, dtype=np.float16)
            decoded = decode_record(
                records[idx],
                version=version,
                dtype=np.float16,
                legal_indices=legal_lists[idx],
            )
            assert decoded["planes"].dtype == np.float16
            np.testing.assert_array_equal(decoded["planes"], direct)
            assert decoded["policy"] == expected_policy
            np.testing.assert_array_equal(decoded["legal_mask"], expected_mask)
            assert decoded["legal_mask"][decoded["policy"]]
            expected_wdl = 0 if board.turn == chess.WHITE else 2
            assert decoded["wdl"] == expected_wdl
            assert decoded["value"] == float(expected_wdl - 1)
            assert int(records[idx]["plies_left"]) == total_plies - idx
            assert np.isclose(decoded["plies_left"], min((total_plies - idx) / 100.0, 2.0))
        board.push(move)


def test_deduplication_and_no_game_leakage(tmp_path: Path) -> None:
    """Identical games must be deduplicated BEFORE train/val/test splitting."""
    pgn_text = (
        '[Event "Classical Open"]\n[Site "Paris"]\n[Result "1-0"]\n'
        '[WhiteElo "2400"]\n[BlackElo "2350"]\n\n'
        "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 1-0\n\n"
    )
    # Write 4 copies of game A + 2 distinct games B, C + 1 Blitz game (should be skipped)
    game_b = (
        '[Event "Classical Open"]\n[Site "Paris"]\n[Result "0-1"]\n'
        '[WhiteElo "2380"]\n[BlackElo "2420"]\n\n'
        "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O 6. Nf3 h6 0-1\n\n"
    )
    game_c = (
        '[Event "Classical Open"]\n[Site "Paris"]\n[Result "1/2-1/2"]\n'
        '[WhiteElo "2500"]\n[BlackElo "2510"]\n\n'
        "1. c4 e5 2. Nc3 Nf6 3. Nf3 Nc6 4. g3 d5 5. cxd5 Nxd5 6. Bg2 Nb6 1/2-1/2\n\n"
    )
    blitz_game = (
        '[Event "World Blitz 2018"]\n[Site "St Petersburg"]\n[Result "1-0"]\n'
        '[WhiteElo "2700"]\n[BlackElo "2690"]\n\n'
        "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 6. Be3 e5 1-0\n\n"
    )
    pgn_dir = tmp_path / "pgns"
    pgn_dir.mkdir()
    (pgn_dir / "sample.pgn").write_text(
        pgn_text * 4 + game_b + game_c + blitz_game + pgn_text.replace("6. Re1 b5", "6. Bh6"), encoding="latin-1"
    )

    out_dir = tmp_path / "out"
    stats = preprocess_pgn_dir(
        pgn_dir=pgn_dir,
        out_dir=out_dir,
        pattern="*.pgn",
        max_games=None,
        min_elo=2200,
        min_plies=10,
        classical_only=True,
        deduplicate_games=True,
        sampling="reservoir",
        train_ratio=0.6,
        val_ratio=0.2,
        seed=7,
        shard_size=8,
        show_progress=False,
    )
    assert stats.skipped_non_classical == 1
    assert stats.skipped_corrupt == 1
    assert stats.skipped_duplicate == 3
    assert stats.games_kept == 3
    with pytest.raises(FileExistsError, match="new output directory"):
        preprocess_pgn_dir(pgn_dir, out_dir)


def test_npy_shards_memmap_sample_alignment_and_four_models(tmp_path: Path) -> None:
    """Full pipeline test: reservoir sampling across 15 ECO files, NPY mmap shards,
    identical sample IDs between lc0 & v2, and forward+backward on all 4 models M1-M4."""
    pgn_dir = Path(".")
    pgn_files = sorted(pgn_dir.glob("KingBaseLite2019-*.pgn"))
    if len(pgn_files) == 0:
        pytest.skip("KingBaseLite2019 PGN files not present")

    out_dir = tmp_path / "processed"
    stats = preprocess_pgn_dir(
        pgn_dir=pgn_dir,
        out_dir=out_dir,
        pattern="KingBaseLite2019-*.pgn",
        max_games=45,
        min_elo=2200,
        min_plies=10,
        classical_only=True,
        deduplicate_games=True,
        sampling="first",  # fast deterministic mode for unit test
        train_ratio=0.70,
        val_ratio=0.15,
        seed=123,
        shard_size=512,  # force multiple NPY shards per split
        show_progress=False,
    )

    assert stats.games_kept == 45
    assert len(stats.per_file_games) == len(pgn_files)
    assert all(count >= 1 for count in stats.per_file_games.values())

    meta = load_meta(out_dir)
    assert (out_dir / "metadata.json").exists()
    assert meta["storage_format"] == STORAGE_FORMAT
    assert meta["record_itemsize_bytes"] == RECORD_DTYPE.itemsize
    assert meta["policy_mapping_version"] == POLICY_MAPPING_VERSION
    assert meta["v2_omits_is960"] is True
    assert meta["includes_legal_mask"] is True
    assert meta["input_representations"]["lc0"] == 112
    assert meta["input_representations"]["v2"] == 51

    # Verify NPY shards exist and support memory mapping (`mmap_mode="r"`)
    train_shards = discover_split_shards(out_dir, "train")
    assert len(train_shards) >= 2  # shard_size=512 produces multiple shards
    rec_mm = np.load(train_shards[0][0], mmap_mode="r")
    idx_mm = np.load(train_shards[0][1], mmap_mode="r")
    off_mm = np.load(train_shards[0][2], mmap_mode="r")
    assert isinstance(rec_mm, np.memmap)
    assert isinstance(idx_mm, np.memmap)
    assert isinstance(off_mm, np.memmap)
    assert len(off_mm) == len(rec_mm) + 1
    del rec_mm, idx_mm, off_mm

    # Verify sample ID alignment between lc0 (112) and v2 (51) across every split
    for split in ("train", "val", "test"):
        ds_lc0 = ChessNumpyDataset(out_dir, split=split, version="lc0")
        ds_v2 = ChessNumpyDataset(out_dir, split=split, version="v2")
        assert len(ds_lc0) == len(ds_v2) == meta["stats"]["splits"][split]["positions"]
        for sample_idx in range(min(len(ds_lc0), 25)):
            s_lc0 = ds_lc0[sample_idx]
            s_v2 = ds_v2[sample_idx]
            assert s_lc0["planes"].shape == (112, 8, 8) and s_lc0["planes"].dtype == np.float16
            assert s_v2["planes"].shape == (51, 8, 8) and s_v2["planes"].dtype == np.float16
            # Current-board piece planes 0..11 must match bit-for-bit
            np.testing.assert_array_equal(s_lc0["planes"][:12], s_v2["planes"][:12])
            assert s_lc0["policy"] == s_v2["policy"]
            assert s_lc0["wdl"] == s_v2["wdl"]
            assert s_lc0["value"] == s_v2["value"]
            assert s_lc0["plies_left"] == s_v2["plies_left"]
            np.testing.assert_array_equal(s_lc0["legal_mask"], s_v2["legal_mask"])
            assert s_lc0["legal_mask"].shape == (POLICY_SIZE,)
            assert s_lc0["legal_mask"].dtype == np.bool_
            assert bool(s_lc0["legal_mask"][s_lc0["policy"]])

    # Verify PyTorch output contract + forward/backward on ALL 4 models (M1, M2, M3, M4)
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from chessnet.data.dataset import ChessDataset
    from chessnet.models import ChessNet
    from chessnet.training import supervised_losses

    model_specs = [
        ("m1", "lc0", "standard"),
        ("m2", "v2", "standard"),
        ("m3", "lc0", "krb"),
        ("m4", "v2", "krb"),
    ]
    for _name, version, kernel in model_specs:
        tds = ChessDataset(out_dir, split="train", version=version)
        batch = next(iter(DataLoader(tds, batch_size=8, shuffle=False)))

        assert batch["planes"].dtype == torch.float16
        assert batch["policy"].dtype == torch.int64
        assert batch["wdl"].dtype == torch.int64
        assert batch["value"].dtype == torch.float16
        assert batch["plies_left"].dtype == torch.float16
        assert batch["legal_mask"].dtype == torch.bool
        assert batch["legal_mask"].shape == (8, POLICY_SIZE)

        # Target policy must be legal for every sample in batch
        assert bool(batch["legal_mask"][torch.arange(8), batch["policy"]].all())

        model = ChessNet(
            version=version,
            head="wdlp",
            channels=96,
            blocks=6,
            backbone="mobilenet",
            kernel=kernel,
            expansion=6,
        )
        policy_logits, value_out = model(batch["planes"])

        losses = supervised_losses(policy_logits, value_out, batch)
        masked_logits = policy_logits.masked_fill(~batch["legal_mask"], -1e9)
        masked_policy_loss = F.cross_entropy(masked_logits, batch["policy"])

        assert torch.isfinite(losses["loss"])
        torch.testing.assert_close(losses["policy_loss"], masked_policy_loss)
        losses["loss"].backward()


def test_game_order_history_matches_both_encoders_across_games_and_shards(tmp_path: Path) -> None:
    import io

    from chessnet.data.storage import GAME_RECORD_DTYPE, ShardedSplitReader, ShardedSplitWriter

    moves = [
        "1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 5. e4 e5 1-0",
        "1. d4 d5 2. c4 e6 1-0",
    ]
    expected = []
    with ShardedSplitWriter(tmp_path / "train", shard_size=15, shuffle_seed=42, game_order=True) as writer:
        for text in [*moves, *moves]:
            game = chess.pgn.read_game(io.StringIO(text))
            records, legal, _ = extract_game_samples(game, white_wdl=2, min_plies=1)
            writer.append_game(records, legal)
            expected.extend(zip(records, legal))

    reader = ShardedSplitReader(tmp_path, "train", GAME_RECORD_DTYPE)
    assert len(reader.shards) > 1
    for idx, (old, legal) in enumerate(expected):
        for version in ("lc0", "v2"):
            rec, indices, history = reader.get_game_record(idx, version)
            baseline = decode_record(old, version=version, legal_indices=legal)
            compact = decode_record(rec, version=version, legal_indices=indices, history_bb=history)
            for field in baseline:
                np.testing.assert_array_equal(baseline[field], compact[field])
