"""Preprocess KingBase / Lichess PGN files into compact train/val/test binary datasets.

Key design choices:
1. Balanced across all PGN files (e.g., all 15 KingBase ECO files A00..E99)
   proportional to file size so every opening family is represented.
2. Strictly split BY GAME (never by position) to prevent data leakage.
3. Single output dataset supports BOTH Input V1.0 (38 planes, no is960) and
   Input V2.0 (51 planes, no is960) on the fly at training time.
4. Low RAM footprint (~50 MB) via buffered streaming writers.

Example usage:
    PYTHONPATH=src python -m chessnet.data.preprocess ^
        --pgn-dir . ^
        --out-dir data/kingbase_30k ^
        --max-games 30000 ^
        --min-elo 2200 ^
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import chess
import chess.pgn
import numpy as np
from tqdm import tqdm

from chessnet.data.storage import RECORD_DTYPE, BufferedRecordWriter
from chessnet.encoding.planes import (
    NUM_PLANES_V1,
    NUM_PLANES_V2,
    extract_raw_features, encode_lc0,
)
from chessnet.encoding.policy_map import encode_move

RESULT_WHITE_WDL: dict[str, int] = {
    "0-1": 0,      # White lost
    "1/2-1/2": 1,  # Draw
    "1-0": 2,      # White won
}


@dataclass
class SplitStats:
    games: int = 0
    positions: int = 0
    wdl_loss: int = 0
    wdl_draw: int = 0
    wdl_win: int = 0


@dataclass
class PreprocessStats:
    total_games_read: int = 0
    games_kept: int = 0
    skipped_result: int = 0
    skipped_variant: int = 0
    skipped_elo: int = 0
    skipped_short: int = 0
    skipped_corrupt: int = 0
    per_file_games: dict[str, int] = field(default_factory=dict)
    splits: dict[str, SplitStats] = field(
        default_factory=lambda: {
            "train": SplitStats(),
            "val": SplitStats(),
            "test": SplitStats(),
        }
    )


def _parse_elo(val: str | None) -> int | None:
    if not val:
        return None
    val = val.strip()
    if not val.isdigit():
        return None
    return int(val)


def _check_headers(
    headers: chess.pgn.Headers,
    min_elo: int,
) -> tuple[int | None, str | None]:
    """Validate game headers. Returns (white_wdl, skip_reason)."""
    result = headers.get("Result", "").strip()
    if result not in RESULT_WHITE_WDL:
        return None, "result"

    variant = headers.get("Variant", "Standard").strip()
    if variant.lower() not in ("standard", ""):
        return None, "variant"

    if headers.get("SetUp", "0").strip() == "1" or "FEN" in headers:
        return None, "variant"

    if min_elo > 0:
        w_elo = _parse_elo(headers.get("WhiteElo"))
        b_elo = _parse_elo(headers.get("BlackElo"))
        if w_elo is None or b_elo is None or w_elo < min_elo or b_elo < min_elo:
            return None, "elo"

    return RESULT_WHITE_WDL[result], None


def extract_game_records(
    game: chess.pgn.Game,
    white_wdl: int,
    min_plies: int = 10,
    skip_opening_plies: int = 0,
    sample_rate: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray | None:
    """Replay a single chess game and return structured `RECORD_DTYPE` array.

    Returns None if the game has fewer than `min_plies` moves or contains an error.
    """
    moves = list(game.mainline_moves())
    total_plies = len(moves)
    if total_plies < min_plies:
        return None

    board = game.board()
    seen_counts: dict[tuple, int] = {}
    records: list[tuple] = []

    for ply_idx, move in enumerate(moves):
        if not board.is_legal(move):
            return None

        key = board._transposition_key()
        rep_count = seen_counts.get(key, 0) + 1
        seen_counts[key] = rep_count

        keep = ply_idx >= skip_opening_plies
        if keep and sample_rate < 1.0 and rng is not None:
            keep = bool(rng.random() < sample_rate)

        if keep:
            (
                pieces_bb,
                ep_sq,
                last_moves_sq,
                checkers_sq,
                flags,
                fullmove,
                halfmove,
                p1_cnt,
                p1_diff,
            ) = extract_raw_features(
                board,
                repetition_count=rep_count,
            )
            policy_idx = encode_move(move, board.turn)
            # Perspective-adjusted WDL: flip 0<->2 when Black is to move, keep 1 (Draw)
            wdl = white_wdl if board.turn == chess.WHITE else (2 - white_wdl)
            plies_left = min(total_plies - ply_idx, 65535)

            records.append(
                (
                    pieces_bb,
                    ep_sq,
                    last_moves_sq,
                    checkers_sq,
                    flags,
                    fullmove,
                    halfmove,
                    p1_cnt,
                    p1_diff,
                    policy_idx,
                    wdl,
                    plies_left,
                    np.packbits(encode_lc0(board, dtype=np.uint8)[:104].reshape(104,64), axis=1, bitorder="little").copy().view("<u8").reshape(104),
                )
            )

        board.push(move)

    if not records:
        return None

    arr = np.empty(len(records), dtype=RECORD_DTYPE)
    for i, rec in enumerate(records):
        arr[i] = rec
    return arr


def _allocate_file_quotas(
    pgn_files: list[Path], max_games: int | None
) -> dict[Path, int | None]:
    """Allocate game quotas proportionally to file size across all PGN files."""
    if max_games is None:
        return {p: None for p in pgn_files}

    sizes = [max(p.stat().st_size, 1) for p in pgn_files]
    total_size = sum(sizes)

    raw = [max_games * (s / total_size) for s in sizes]
    quotas = [int(math.floor(x)) for x in raw]
    # Distribute rounding remainder to files with largest fractional parts
    remainder = max_games - sum(quotas)
    frac_order = sorted(
        range(len(pgn_files)), key=lambda i: raw[i] - quotas[i], reverse=True
    )
    for i in frac_order[:remainder]:
        quotas[i] += 1

    # Ensure every file gets at least 1 game when max_games >= len(pgn_files)
    if max_games >= len(pgn_files):
        for i in range(len(quotas)):
            if quotas[i] == 0:
                donor = max(range(len(quotas)), key=lambda j: quotas[j])
                quotas[donor] -= 1
                quotas[i] = 1

    return {p: q for p, q in zip(pgn_files, quotas)}


def preprocess_pgn_dir(
    pgn_dir: Path,
    out_dir: Path,
    pattern: str = "*.pgn",
    max_games: int | None = 30000,
    min_elo: int = 2200,
    min_plies: int = 10,
    skip_opening_plies: int = 0,
    sample_rate: float = 1.0,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    seed: int = 42,
    buffer_size: int = 65536,
    show_progress: bool = True,
) -> PreprocessStats:
    """Process all matching PGN files into `train.bin`, `val.bin`, `test.bin`, and `meta.json`."""
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio <= 1.0):
        raise ValueError("Invalid split ratios: require train_ratio + val_ratio <= 1.0")

    pgn_files = sorted(pgn_dir.glob(pattern))
    if not pgn_files:
        raise FileNotFoundError(f"No PGN files matching {pattern!r} in {pgn_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    quotas = _allocate_file_quotas(pgn_files, max_games)
    rng = np.random.default_rng(seed)
    stats = PreprocessStats()

    t0 = time.perf_counter()

    with (
        BufferedRecordWriter(out_dir / "train.bin", buffer_size=buffer_size, shuffle_seed=seed + 1) as w_train,
        BufferedRecordWriter(out_dir / "val.bin", buffer_size=buffer_size, shuffle_seed=seed + 2) as w_val,
        BufferedRecordWriter(out_dir / "test.bin", buffer_size=buffer_size, shuffle_seed=seed + 3) as w_test,
    ):
        writers = {"train": w_train, "val": w_val, "test": w_test}
        pbar = tqdm(
            total=max_games,
            desc="Games kept",
            unit="game",
            disable=not show_progress,
        )

        for pgn_path in pgn_files:
            quota = quotas[pgn_path]
            kept_this_file = 0

            with pgn_path.open("r", encoding="latin-1", errors="replace") as f:
                while quota is None or kept_this_file < quota:
                    # Fast header scan before parsing full movetext if possible
                    try:
                        game = chess.pgn.read_game(f)
                    except Exception:
                        stats.skipped_corrupt += 1
                        continue

                    if game is None:
                        break

                    stats.total_games_read += 1
                    white_wdl, skip_reason = _check_headers(game.headers, min_elo=min_elo)
                    if skip_reason is not None or white_wdl is None:
                        if skip_reason == "result":
                            stats.skipped_result += 1
                        elif skip_reason == "variant":
                            stats.skipped_variant += 1
                        elif skip_reason == "elo":
                            stats.skipped_elo += 1
                        continue

                    try:
                        arr = extract_game_records(
                            game,
                            white_wdl=white_wdl,
                            min_plies=min_plies,
                            skip_opening_plies=skip_opening_plies,
                            sample_rate=sample_rate,
                            rng=rng,
                        )
                    except Exception:
                        stats.skipped_corrupt += 1
                        continue

                    if arr is None:
                        stats.skipped_short += 1
                        continue

                    # Assign entire game to one split (prevents train/val/test leakage)
                    r = float(rng.random())
                    if r < train_ratio:
                        split = "train"
                    elif r < train_ratio + val_ratio:
                        split = "val"
                    else:
                        split = "test"

                    writers[split].append_many(arr)

                    sp = stats.splits[split]
                    sp.games += 1
                    sp.positions += len(arr)
                    wdl_col = arr["wdl"]
                    sp.wdl_loss += int(np.sum(wdl_col == 0))
                    sp.wdl_draw += int(np.sum(wdl_col == 1))
                    sp.wdl_win += int(np.sum(wdl_col == 2))

                    kept_this_file += 1
                    stats.games_kept += 1
                    pbar.update(1)

            stats.per_file_games[pgn_path.name] = kept_this_file

        pbar.close()

    elapsed = time.perf_counter() - t0
    meta = {
        "created_at_seconds": round(elapsed, 2),
        "record_itemsize_bytes": RECORD_DTYPE.itemsize,
        "num_planes": {"v1": NUM_PLANES_V1, "v2": NUM_PLANES_V2, "fx52":52, "lc0":112},
        "omits_is960": False,
        "config": {
            "pgn_dir": str(pgn_dir),
            "pattern": pattern,
            "max_games": max_games,
            "min_elo": min_elo,
            "min_plies": min_plies,
            "skip_opening_plies": skip_opening_plies,
            "sample_rate": sample_rate,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": round(1.0 - train_ratio - val_ratio, 6),
            "seed": seed,
        },
        "stats": {
            "total_games_read": stats.total_games_read,
            "games_kept": stats.games_kept,
            "skipped_result": stats.skipped_result,
            "skipped_variant": stats.skipped_variant,
            "skipped_elo": stats.skipped_elo,
            "skipped_short": stats.skipped_short,
            "skipped_corrupt": stats.skipped_corrupt,
            "per_file_games": stats.per_file_games,
            "splits": {k: asdict(v) for k, v in stats.splits.items()},
        },
    }

    with (out_dir / "meta.json").open("w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    return stats


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Preprocess KingBase/Lichess PGN files into compact V1/V2 chess datasets."
    )
    p.add_argument("--pgn-dir", type=Path, default=Path("."), help="Directory containing .pgn files")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for train/val/test .bin + meta.json")
    p.add_argument("--pattern", type=str, default="KingBaseLite2019-*.pgn", help="Glob pattern for PGN files")
    p.add_argument(
        "--max-games",
        type=int,
        default=30000,
        help="Total valid games to keep across all PGN files (use -1 for all games)",
    )
    p.add_argument("--min-elo", type=int, default=2200, help="Minimum Elo for both players (0 to disable)")
    p.add_argument("--min-plies", type=int, default=10, help="Minimum half-moves per game")
    p.add_argument("--skip-opening-plies", type=int, default=0, help="Optional opening plies to skip per game")
    p.add_argument("--sample-rate", type=float, default=1.0, help="Position keep probability in (0, 1]")
    p.add_argument("--train-ratio", type=float, default=0.90, help="Fraction of games for train split")
    p.add_argument("--val-ratio", type=float, default=0.05, help="Fraction of games for val split")
    p.add_argument("--seed", type=int, default=42, help="Random seed for game split and buffer shuffling")
    p.add_argument("--buffer-size", type=int, default=65536, help="Positions buffered in RAM before flushing")
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    max_games = None if args.max_games < 0 else args.max_games
    stats = preprocess_pgn_dir(
        pgn_dir=args.pgn_dir,
        out_dir=args.out_dir,
        pattern=args.pattern,
        max_games=max_games,
        min_elo=args.min_elo,
        min_plies=args.min_plies,
        skip_opening_plies=args.skip_opening_plies,
        sample_rate=args.sample_rate,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        buffer_size=args.buffer_size,
    )
    print(f"\nDone! Kept {stats.games_kept:,} / {stats.total_games_read:,} games.")
    for name, sp in stats.splits.items():
        print(
            f"  {name:5s}: {sp.games:6,d} games | {sp.positions:9,d} positions "
            f"(L={sp.wdl_loss:,}, D={sp.wdl_draw:,}, W={sp.wdl_win:,})"
        )
    print(f"Saved metadata to {args.out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
