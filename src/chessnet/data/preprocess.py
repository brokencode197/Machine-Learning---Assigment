"""Preprocess PGN files into NPY-sharded datasets for Lc0 (112) & FX (51) models.

Implements all requirements in `README_DATA.md`:
1. Classical game filtering: rejects rapid/blitz/bullet/fast events & time controls,
   Chess960/variants, custom FEN setups, invalid results, low Elo, and short games.
2. Seeded Reservoir Sampling balanced across all PGN files (e.g., 15 KingBase ECO files)
   so sampled games span the entire dataset rather than only the first N games.
3. Game-level deduplication (canonical UCI move-sequence hash) BEFORE train/val/test
   splitting to prevent data leakage.
4. Single unified NPY-sharded output serves ALL 4 models (M1-M4: Lc0 112 & FX 51)
   with identical sample IDs, splits, Policy/WDL/Plies labels, and CSR legal move masks.
5. Writes comprehensive `metadata.json` documenting all filters, stats, and formats.

Example usage:
    python scripts/preprocess.py ^
        --pgn-dir . ^
        --out-dir datasets/processed/experiment_30k ^
        --max-games 30000 ^
        --min-elo 2200 ^
        --seed 42
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import uuid
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Literal, Mapping

import chess
import chess.pgn
import numpy as np
from tqdm import tqdm

from chessnet.data.storage import (
    DATASET_VERSION,
    GAME_STORAGE_FORMAT,
    GAME_RECORD_DTYPE,
    PACKED_GAME_STORAGE_FORMAT,
    PACKED_GAME_RECORD_DTYPE,
    RECORD_DTYPE,
    STORAGE_FORMAT,
    ShardedSplitWriter,
)
from chessnet.encoding.planes import (
    NUM_PLANES_LC0,
    NUM_PLANES_V1,
    NUM_PLANES_V2,
    board_piece_bitboards_wb,
    extract_raw_features,
)
from chessnet.encoding.policy_map import (
    POLICY_MAPPING_VERSION,
    encode_legal_moves,
    encode_move,
)

SamplingMethod = Literal["reservoir", "first"]

RESULT_WHITE_WDL: dict[str, int] = {
    "0-1": 0,      # White lost
    "1/2-1/2": 1,  # Draw
    "1-0": 2,      # White won
}

# Reject fast time-control events and non-standard chess variants in Event/Site headers
# (essential for KingBase where TimeControl tags are omitted, and top games are World Blitz/Rapid)
NON_CLASSICAL_EVENT_RE = re.compile(
    r"\b("
    r"blitz|rapid|bullet|hyperbullet|ultrabullet|superblitz|armageddon|lightning|"
    r"chess960|fischerandom|960|crazyhouse|atomic|antichess|bughouse|horde|"
    r"simul|blindfold|titled\s+tuesday|speed\s+chess"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class SplitStats:
    games: int = 0
    positions: int = 0
    num_shards: int = 0
    size_bytes: int = 0
    wdl_loss: int = 0
    wdl_draw: int = 0
    wdl_win: int = 0


@dataclass
class PreprocessStats:
    total_games_read: int = 0
    eligible_games_scanned: int = 0
    games_kept: int = 0
    skipped_result: int = 0
    skipped_variant: int = 0
    skipped_non_classical: int = 0
    skipped_elo: int = 0
    skipped_short: int = 0
    skipped_duplicate: int = 0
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


def _parse_estimated_seconds(time_control: str | None) -> int | None:
    """Parse PGN TimeControl tag into estimated game seconds (`base + 40 * inc`).

    Returns None if missing/unknown/untimed (e.g. `?`, `-`, empty), so KingBase
    games without TimeControl tags are filtered via Event/Site keywords instead.
    """
    if not time_control:
        return None
    tc = time_control.strip()
    if tc in ("", "?", "-", "*"):
        return None
    # Handle multi-stage FIDE controls like "40/5400+30:1800+30" -> sum stages
    total = 0
    parsed_any = False
    for stage in tc.split(":"):
        stage = stage.strip()
        if "/" in stage:
            # e.g. "40/7200" or "40/5400+30"
            _, rest = stage.split("/", 1)
        else:
            rest = stage
        if "+" in rest:
            base_s, inc_s = rest.split("+", 1)
            if base_s.isdigit() and inc_s.isdigit():
                total += int(base_s) + 40 * int(inc_s)
                parsed_any = True
        elif rest.isdigit():
            total += int(rest)
            parsed_any = True
    return total if parsed_any else None


def _check_headers(
    headers: Mapping[str, str],
    min_elo: int,
    classical_only: bool = True,
    min_time_control: int = 1500,
) -> tuple[int | None, str | None]:
    """Validate game headers. Returns `(white_wdl, skip_reason)`."""
    result = headers.get("Result", "").strip()
    if result not in RESULT_WHITE_WDL:
        return None, "result"

    variant = headers.get("Variant", "Standard").strip()
    if variant.lower() not in ("standard", ""):
        return None, "variant"

    if headers.get("SetUp", "0").strip() == "1" or "FEN" in headers:
        return None, "variant"

    if classical_only:
        event = headers.get("Event", "")
        site = headers.get("Site", "")
        if NON_CLASSICAL_EVENT_RE.search(event) or NON_CLASSICAL_EVENT_RE.search(site):
            return None, "non_classical"
        est_sec = _parse_estimated_seconds(headers.get("TimeControl"))
        if est_sec is not None and est_sec < min_time_control:
            return None, "non_classical"

    if min_elo > 0:
        w_elo = _parse_elo(headers.get("WhiteElo"))
        b_elo = _parse_elo(headers.get("BlackElo"))
        if w_elo is None or b_elo is None or w_elo < min_elo or b_elo < min_elo:
            return None, "elo"

    return RESULT_WHITE_WDL[result], None


def compute_game_hash(moves: list[chess.Move]) -> bytes:
    """Compute canonical 16-byte hash of a game's mainline UCI move sequence."""
    payload = " ".join(m.uci() for m in moves).encode("ascii")
    return hashlib.blake2b(payload, digest_size=16).digest()


def extract_game_samples(
    game: chess.pgn.Game,
    white_wdl: int,
    min_plies: int = 10,
    skip_opening_plies: int = 0,
    sample_rate: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[np.ndarray], bytes] | None:
    """Replay a single chess game and return `(records, legal_move_lists, game_hash)`.

    Uses O(1) incremental history deque for Lc0 (112) and fast transposition tracking
    for repetitions, avoiding O(ply) board copying/popping.

    Returns None if the game has fewer than `min_plies` moves or contains an illegal move.
    """
    if game.errors:
        return None
    moves = list(game.mainline_moves())
    total_plies = len(moves)
    if total_plies < min_plies:
        return None

    board = game.board()
    seen_counts: dict[tuple, int] = {}
    history_deque: deque[tuple[tuple[int, ...], tuple[int, ...], bool]] = deque(maxlen=8)
    records: list[tuple] = []
    legal_lists: list[np.ndarray] = []

    for ply_idx, move in enumerate(moves):
        if not board.is_legal(move):
            return None

        key = board._transposition_key()
        rep_count = seen_counts.get(key, 0) + 1
        seen_counts[key] = rep_count

        w_bbs, b_bbs = board_piece_bitboards_wb(board)
        history_deque.append((w_bbs, b_bbs, rep_count >= 2))

        keep = ply_idx >= skip_opening_plies
        if keep and sample_rate < 1.0 and rng is not None:
            keep = bool(rng.random() < sample_rate)

        if keep:
            (
                history_bb,
                history_reps,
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
                history_states=history_deque,
            )
            policy_idx = encode_move(move, board.turn)
            legal_idx = encode_legal_moves(board)
            # Perspective-adjusted WDL: flip 0<->2 when Black is to move, keep 1 (Draw)
            wdl = white_wdl if board.turn == chess.WHITE else (2 - white_wdl)
            plies_left = min(total_plies - ply_idx, 65535)

            records.append(
                (
                    history_bb,
                    history_reps,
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
                )
            )
            legal_lists.append(legal_idx)

        board.push(move)

    if not records:
        return None

    arr = np.empty(len(records), dtype=RECORD_DTYPE)
    for i, rec in enumerate(records):
        arr[i] = rec
    return arr, legal_lists, compute_game_hash(moves)


def extract_game_records(
    game: chess.pgn.Game,
    white_wdl: int,
    min_plies: int = 10,
    skip_opening_plies: int = 0,
    sample_rate: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray | None:
    """Backward-compatible helper returning only `RECORD_DTYPE` array for a game."""
    res = extract_game_samples(
        game,
        white_wdl=white_wdl,
        min_plies=min_plies,
        skip_opening_plies=skip_opening_plies,
        sample_rate=sample_rate,
        rng=rng,
    )
    return None if res is None else res[0]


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


def _record_header_skip(stats: PreprocessStats, reason: str | None) -> None:
    if reason == "result":
        stats.skipped_result += 1
    elif reason == "variant":
        stats.skipped_variant += 1
    elif reason == "non_classical":
        stats.skipped_non_classical += 1
    elif reason == "elo":
        stats.skipped_elo += 1


def _reservoir_sample_file_offsets(
    pgn_path: Path,
    quota: int | None,
    min_elo: int,
    classical_only: bool,
    min_time_control: int,
    rng: np.random.Generator,
    stats: PreprocessStats,
) -> list[tuple[int, int]]:
    """Fast binary Pass-1 header scan with Algorithm-R Reservoir Sampling.

    Returns a list of `(byte_offset, white_wdl)` pairs sampled uniformly across
    all eligible games in `pgn_path`, oversampled slightly to allow replacing
    short/duplicate/corrupt games in Pass 2.
    """
    reservoir_cap = None if quota is None else max(int(quota * 1.15) + 64, quota)
    reservoir: list[tuple[int, int]] = []
    eligible_seen = 0

    def _consider(offset: int, headers: dict[str, str]) -> None:
        nonlocal eligible_seen
        stats.total_games_read += 1
        white_wdl, skip_reason = _check_headers(
            headers,
            min_elo=min_elo,
            classical_only=classical_only,
            min_time_control=min_time_control,
        )
        if skip_reason is not None or white_wdl is None:
            _record_header_skip(stats, skip_reason)
            return

        eligible_seen += 1
        stats.eligible_games_scanned += 1
        if reservoir_cap is None:
            reservoir.append((offset, white_wdl))
        elif len(reservoir) < reservoir_cap:
            reservoir.append((offset, white_wdl))
        else:
            j = int(rng.integers(0, eligible_seen))
            if j < reservoir_cap:
                reservoir[j] = (offset, white_wdl)

    current_offset: int | None = None
    current_headers: dict[str, str] = {}
    in_headers = False
    pos = 0

    with pgn_path.open("rb") as f:
        for line in f:
            line_len = len(line)
            if line and line[0] == 91:  # b'['
                q1 = line.find(b'"')
                if q1 > 2:
                    q2 = line.rfind(b'"')
                    if q2 > q1:
                        if not in_headers:
                            if current_offset is not None and current_headers:
                                _consider(current_offset, current_headers)
                            current_offset = pos
                            current_headers = {}
                            in_headers = True
                        key = line[1:q1].strip().decode("latin-1")
                        val = line[q1 + 1 : q2].decode("latin-1")
                        current_headers[key] = val
            elif in_headers and (line == b"\r\n" or line == b"\n"):
                in_headers = False
            pos += line_len

    if current_offset is not None and current_headers:
        _consider(current_offset, current_headers)

    if len(reservoir) > 1:
        # Shuffle reservoir so backup games beyond `quota` are also uniformly random
        perm = rng.permutation(len(reservoir))
        reservoir = [reservoir[i] for i in perm.tolist()]

    return reservoir


def _first_sample_file_offsets(
    pgn_path: Path,
    quota: int | None,
    min_elo: int,
    classical_only: bool,
    min_time_control: int,
    stats: PreprocessStats,
) -> list[tuple[int, int]]:
    """Fast binary Pass-1 header scan keeping the first `quota` (+overflow) eligible games."""
    cap = None if quota is None else max(int(quota * 1.15) + 64, quota)
    selected: list[tuple[int, int]] = []

    def _consider(offset: int, headers: dict[str, str]) -> bool:
        stats.total_games_read += 1
        white_wdl, skip_reason = _check_headers(
            headers,
            min_elo=min_elo,
            classical_only=classical_only,
            min_time_control=min_time_control,
        )
        if skip_reason is not None or white_wdl is None:
            _record_header_skip(stats, skip_reason)
            return False
        stats.eligible_games_scanned += 1
        selected.append((offset, white_wdl))
        return cap is not None and len(selected) >= cap

    current_offset: int | None = None
    current_headers: dict[str, str] = {}
    in_headers = False
    pos = 0
    done = False

    with pgn_path.open("rb") as f:
        for line in f:
            line_len = len(line)
            if line and line[0] == 91:  # b'['
                q1 = line.find(b'"')
                if q1 > 2:
                    q2 = line.rfind(b'"')
                    if q2 > q1:
                        if not in_headers:
                            if current_offset is not None and current_headers:
                                if _consider(current_offset, current_headers):
                                    done = True
                                    break
                            current_offset = pos
                            current_headers = {}
                            in_headers = True
                        key = line[1:q1].strip().decode("latin-1")
                        val = line[q1 + 1 : q2].decode("latin-1")
                        current_headers[key] = val
            elif in_headers and (line == b"\r\n" or line == b"\n"):
                in_headers = False
            pos += line_len

    if not done and current_offset is not None and current_headers:
        _consider(current_offset, current_headers)

    return selected


def _scan_file_offsets_worker(
    task: tuple[Path, int | None, int, bool, int, str, int],
) -> tuple[Path, list[tuple[int, int]], PreprocessStats]:
    """Top-level picklable worker for parallel Pass-1 header scanning."""
    pgn_path, quota, min_elo, classical_only, min_time_control, sampling, file_seed = task
    local_stats = PreprocessStats()
    if sampling == "reservoir":
        local_rng = np.random.default_rng(file_seed)
        sampled = _reservoir_sample_file_offsets(
            pgn_path=pgn_path,
            quota=quota,
            min_elo=min_elo,
            classical_only=classical_only,
            min_time_control=min_time_control,
            rng=local_rng,
            stats=local_stats,
        )
    else:
        sampled = _first_sample_file_offsets(
            pgn_path=pgn_path,
            quota=quota,
            min_elo=min_elo,
            classical_only=classical_only,
            min_time_control=min_time_control,
            stats=local_stats,
        )
    return pgn_path, sampled, local_stats


def _extract_chunk_worker(
    task: tuple[Path, list[tuple[int, int]], int, int, float, int],
) -> list[tuple[str, object]]:
    """Top-level picklable worker: seeks PGN offsets and extracts game samples in parallel."""
    pgn_path, items, min_plies, skip_opening_plies, sample_rate, chunk_seed = task
    local_rng = np.random.default_rng(chunk_seed)
    results: list[tuple[str, object]] = []

    with pgn_path.open("r", encoding="latin-1", errors="replace") as f:
        for offset, white_wdl in items:
            f.seek(offset)
            try:
                game = chess.pgn.read_game(f)
            except ValueError:
                results.append(("corrupt", None))
                continue
            if game is None:
                continue
            try:
                res = extract_game_samples(
                    game,
                    white_wdl=white_wdl,
                    min_plies=min_plies,
                    skip_opening_plies=skip_opening_plies,
                    sample_rate=sample_rate,
                    rng=local_rng,
                )
            except (chess.IllegalMoveError, chess.InvalidMoveError, chess.AmbiguousMoveError):
                results.append(("corrupt", None))
                continue

            if res is None:
                results.append(("corrupt" if game.errors else "short", None))
            else:
                results.append(("ok", res))
    return results


def _merge_scan_stats(dst: PreprocessStats, src: PreprocessStats) -> None:
    dst.total_games_read += src.total_games_read
    dst.eligible_games_scanned += src.eligible_games_scanned
    dst.skipped_result += src.skipped_result
    dst.skipped_variant += src.skipped_variant
    dst.skipped_non_classical += src.skipped_non_classical
    dst.skipped_elo += src.skipped_elo


def preprocess_pgn_dir(
    pgn_dir: Path,
    out_dir: Path,
    pattern: str = "*.pgn",
    max_games: int | None = 30000,
    min_elo: int = 2200,
    min_plies: int = 10,
    classical_only: bool = True,
    min_time_control: int = 1500,
    deduplicate_games: bool = True,
    sampling: SamplingMethod = "reservoir",
    skip_opening_plies: int = 0,
    sample_rate: float = 1.0,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    seed: int = 42,
    shard_size: int = 65536,
    show_progress: bool = True,
    game_order: bool = False,
    compact_board: bool = False,
    num_workers: int = 1,
    chunk_size: int = 64,
) -> PreprocessStats:
    """Process PGN files into NPY-sharded `train/`, `val/`, `test/` and `metadata.json`."""
    if compact_board:
        game_order = True
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio <= 1.0):
        raise ValueError("Invalid split ratios: require train_ratio + val_ratio <= 1.0")
    if sampling not in ("reservoir", "first"):
        raise ValueError(f"Unknown sampling method: {sampling!r}. Use 'reservoir' or 'first'.")

    if game_order and (sample_rate != 1 or skip_opening_plies != 0):
        raise ValueError("Game-order storage needs every ply for history reconstruction")
    if num_workers < 0:
        raise ValueError("num_workers must be >= 0 (0 = auto cpu_count)")
    effective_workers = (os.cpu_count() or 1) if num_workers == 0 else num_workers
    effective_chunk = max(1, int(chunk_size))

    pgn_files = sorted(pgn_dir.glob(pattern))
    if not pgn_files:
        raise FileNotFoundError(f"No PGN files matching {pattern!r} in {pgn_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if any((out_dir / name).exists() for name in ("train", "val", "test", "metadata.json", "meta.json")):
        raise FileExistsError(f"Dataset files already exist in {out_dir}. Choose a new output directory.")
    # Claim the destination before opening any writers, including concurrent runs.
    (out_dir / "train").mkdir()
    quotas = _allocate_file_quotas(pgn_files, max_games)
    rng = np.random.default_rng(seed)
    stats = PreprocessStats()
    seen_game_hashes: set[bytes] = set()

    t0 = time.perf_counter()

    with (
        ShardedSplitWriter(out_dir / "train", shard_size=shard_size, game_order=game_order, compact_board=compact_board, shuffle_seed=seed + 1) as w_train,
        ShardedSplitWriter(out_dir / "val", shard_size=shard_size, game_order=game_order, compact_board=compact_board, shuffle_seed=seed + 2) as w_val,
        ShardedSplitWriter(out_dir / "test", shard_size=shard_size, game_order=game_order, compact_board=compact_board, shuffle_seed=seed + 3) as w_test,
    ):
        writers = {"train": w_train, "val": w_val, "test": w_test}
        pbar = tqdm(
            total=max_games,
            desc="Games kept",
            unit="game",
            disable=not show_progress,
        )

        def _commit_extracted(res: tuple[np.ndarray, list[np.ndarray], bytes]) -> bool:
            arr, legal_lists, game_hash = res
            if deduplicate_games:
                if game_hash in seen_game_hashes:
                    stats.skipped_duplicate += 1
                    return False
                seen_game_hashes.add(game_hash)

            # Assign entire game to one split (prevents train/val/test leakage)
            r = float(rng.random())
            if r < train_ratio:
                split = "train"
            elif r < train_ratio + val_ratio:
                split = "val"
            else:
                split = "test"

            writers[split].append_game(arr, legal_lists)

            sp = stats.splits[split]
            sp.games += 1
            sp.positions += len(arr)
            wdl_col = arr["wdl"]
            sp.wdl_loss += int(np.sum(wdl_col == 0))
            sp.wdl_draw += int(np.sum(wdl_col == 1))
            sp.wdl_win += int(np.sum(wdl_col == 2))
            return True

        def _ingest_game(game: chess.pgn.Game, white_wdl: int) -> bool:
            try:
                res = extract_game_samples(
                    game,
                    white_wdl=white_wdl,
                    min_plies=min_plies,
                    skip_opening_plies=skip_opening_plies,
                    sample_rate=sample_rate,
                    rng=rng,
                )
            except (chess.IllegalMoveError, chess.InvalidMoveError, chess.AmbiguousMoveError):
                stats.skipped_corrupt += 1
                return False

            if res is None:
                if game.errors:
                    stats.skipped_corrupt += 1
                else:
                    stats.skipped_short += 1
                return False

            return _commit_extracted(res)

        if effective_workers > 1:
            with ProcessPoolExecutor(max_workers=effective_workers) as executor:
                # Pass 1: Parallel header & offset scan across PGN files
                scan_tasks = [
                    (
                        pgn_path,
                        quotas[pgn_path],
                        min_elo,
                        classical_only,
                        min_time_control,
                        sampling,
                        seed + 10007 * (idx + 1),
                    )
                    for idx, pgn_path in enumerate(pgn_files)
                ]
                scanned_by_file: list[tuple[Path, list[tuple[int, int]]]] = []
                for pgn_path, sampled, local_stats in executor.map(_scan_file_offsets_worker, scan_tasks):
                    _merge_scan_stats(stats, local_stats)
                    scanned_by_file.append((pgn_path, sampled))

                # Pass 2: Parallel game parsing & feature extraction in bounded chunks
                chunk_counter = 0
                for pgn_path, sampled in scanned_by_file:
                    quota = quotas[pgn_path]
                    kept_this_file = 0
                    primary_n = len(sampled) if quota is None else min(len(sampled), quota)
                    primary = sorted(sampled[:primary_n], key=lambda x: x[0])
                    fallback = sampled[primary_n:]
                    ordered_items = primary + fallback

                    chunks = [
                        (
                            pgn_path,
                            ordered_items[i : i + effective_chunk],
                            min_plies,
                            skip_opening_plies,
                            sample_rate,
                            seed + 1000003 + (chunk_counter + j) * 97,
                        )
                        for j, i in enumerate(range(0, len(ordered_items), effective_chunk))
                    ]
                    chunk_counter += len(chunks)

                    # Bound in-flight futures so RAM stays low on huge PGN sets
                    max_in_flight = effective_workers * 4
                    in_flight: deque = deque()
                    chunk_iter = iter(chunks)

                    for _ in range(min(max_in_flight, len(chunks))):
                        in_flight.append(executor.submit(_extract_chunk_worker, next(chunk_iter)))

                    while in_flight:
                        fut = in_flight.popleft()
                        chunk_results = fut.result()
                        if quota is None or kept_this_file < quota:
                            try:
                                in_flight.append(executor.submit(_extract_chunk_worker, next(chunk_iter)))
                            except StopIteration:
                                pass

                        for status, payload in chunk_results:
                            if quota is not None and kept_this_file >= quota:
                                break
                            if status == "corrupt":
                                stats.skipped_corrupt += 1
                            elif status == "short":
                                stats.skipped_short += 1
                            elif status == "ok" and payload is not None:
                                if _commit_extracted(payload):
                                    kept_this_file += 1
                                    stats.games_kept += 1
                                    pbar.update(1)

                        if quota is not None and kept_this_file >= quota:
                            for pending in in_flight:
                                pending.cancel()
                            in_flight.clear()
                            break

                    stats.per_file_games[pgn_path.name] = kept_this_file
        else:
            for pgn_path in pgn_files:
                quota = quotas[pgn_path]
                kept_this_file = 0

                if sampling == "reservoir":
                    sampled = _reservoir_sample_file_offsets(
                        pgn_path=pgn_path,
                        quota=quota,
                        min_elo=min_elo,
                        classical_only=classical_only,
                        min_time_control=min_time_control,
                        rng=rng,
                        stats=stats,
                    )
                    # Primary batch sorted by offset for sequential I/O; keep overflow as fallback
                    primary_n = len(sampled) if quota is None else min(len(sampled), quota)
                    primary = sorted(sampled[:primary_n], key=lambda x: x[0])
                    fallback = sampled[primary_n:]

                    with pgn_path.open("r", encoding="latin-1", errors="replace") as f:
                        for offset, white_wdl in primary + fallback:
                            if quota is not None and kept_this_file >= quota:
                                break
                            f.seek(offset)
                            try:
                                game = chess.pgn.read_game(f)
                            except ValueError:
                                stats.skipped_corrupt += 1
                                continue
                            if game is None:
                                continue
                            if _ingest_game(game, white_wdl):
                                kept_this_file += 1
                                stats.games_kept += 1
                                pbar.update(1)
                else:
                    with pgn_path.open("r", encoding="latin-1", errors="replace") as f:
                        while quota is None or kept_this_file < quota:
                            try:
                                game = chess.pgn.read_game(f)
                            except ValueError:
                                stats.skipped_corrupt += 1
                                continue
                            if game is None:
                                break

                            stats.total_games_read += 1
                            white_wdl, skip_reason = _check_headers(
                                game.headers,
                                min_elo=min_elo,
                                classical_only=classical_only,
                                min_time_control=min_time_control,
                            )
                            if skip_reason is not None or white_wdl is None:
                                _record_header_skip(stats, skip_reason)
                                continue
                            stats.eligible_games_scanned += 1
                            if _ingest_game(game, white_wdl):
                                kept_this_file += 1
                                stats.games_kept += 1
                                pbar.update(1)

                stats.per_file_games[pgn_path.name] = kept_this_file

        pbar.close()

    # Finalize per-split shard counts & byte sizes after writers flush
    total_size_bytes = 0
    for split_name, writer in writers.items():
        sp = stats.splits[split_name]
        sp.num_shards = writer.num_shards
        sp.size_bytes = writer.total_bytes
        total_size_bytes += writer.total_bytes

    total_positions = sum(sp.positions for sp in stats.splits.values())
    total_wdl_loss = sum(sp.wdl_loss for sp in stats.splits.values())
    total_wdl_draw = sum(sp.wdl_draw for sp in stats.splits.values())
    total_wdl_win = sum(sp.wdl_win for sp in stats.splits.values())

    elapsed = time.perf_counter() - t0
    meta = {
        "dataset_version": DATASET_VERSION,
        "dataset_id": uuid.uuid4().hex,
        "created_at_seconds": round(elapsed, 2),
        "storage_format": (
            PACKED_GAME_STORAGE_FORMAT
            if compact_board
            else (GAME_STORAGE_FORMAT if game_order else STORAGE_FORMAT)
        ),
        "shard_size": shard_size,
        "record_itemsize_bytes": (
            PACKED_GAME_RECORD_DTYPE
            if compact_board
            else (GAME_RECORD_DTYPE if game_order else RECORD_DTYPE)
        ).itemsize,
        "total_size_bytes": total_size_bytes,
        "policy_mapping_version": POLICY_MAPPING_VERSION,
        "input_representations": {
            "lc0": NUM_PLANES_LC0,
            "v2": NUM_PLANES_V2,
            "v1": NUM_PLANES_V1,
            "fx52": 52,
        },
        "v2_omits_is960": True,
        "includes_legal_mask": True,
        "plies_normalization": {
            "stored_raw_integer": True,
            "default_ply_scale": 100.0,
            "default_max_ply_norm": 2.0,
        },
        "sampling_method": f"{sampling}_eco_balanced",
        "seed": seed,
        "pgn_filter_criteria": {
            "pgn_dir": str(pgn_dir),
            "pattern": pattern,
            "max_games": max_games,
            "min_elo": min_elo,
            "min_plies": min_plies,
            "classical_only": classical_only,
            "min_time_control_seconds": min_time_control,
            "excluded_event_regex": NON_CLASSICAL_EVENT_RE.pattern if classical_only else None,
            "deduplicate_games": deduplicate_games,
            "skip_opening_plies": skip_opening_plies,
            "sample_rate": sample_rate,
        },
        "split_ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": round(1.0 - train_ratio - val_ratio, 6),
        },
        "stats": {
            "total_games_read": stats.total_games_read,
            "eligible_games_scanned": stats.eligible_games_scanned,
            "games_kept": stats.games_kept,
            "total_positions": total_positions,
            "skipped_result": stats.skipped_result,
            "skipped_variant": stats.skipped_variant,
            "skipped_non_classical": stats.skipped_non_classical,
            "skipped_elo": stats.skipped_elo,
            "skipped_short": stats.skipped_short,
            "skipped_duplicate": stats.skipped_duplicate,
            "skipped_corrupt": stats.skipped_corrupt,
            "wdl_distribution": {
                "loss": total_wdl_loss,
                "draw": total_wdl_draw,
                "win": total_wdl_win,
                "loss_ratio": round(total_wdl_loss / max(total_positions, 1), 6),
                "draw_ratio": round(total_wdl_draw / max(total_positions, 1), 6),
                "win_ratio": round(total_wdl_win / max(total_positions, 1), 6),
            },
            "per_file_games": stats.per_file_games,
            "splits": {k: asdict(v) for k, v in stats.splits.items()},
        },
    }

    with (out_dir / "metadata.json").open("w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    return stats


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Preprocess PGN files into NPY-sharded Lc0 (112) & FX (51) chess datasets."
    )
    p.add_argument("--pgn-dir", type=Path, default=Path("."), help="Directory containing .pgn files")
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for metadata.json and train/val/test NPY shards",
    )
    p.add_argument("--pattern", type=str, default="KingBaseLite2019-*.pgn", help="Glob pattern for PGN files")
    p.add_argument(
        "--max-games",
        type=int,
        default=30000,
        help="Total valid games to keep across all PGN files (use -1 for all games)",
    )
    p.add_argument("--min-elo", type=int, default=2200, help="Minimum Elo for both players (0 to disable)")
    p.add_argument("--min-plies", type=int, default=10, help="Minimum half-moves per game")
    p.add_argument(
        "--allow-fast-games",
        action="store_true",
        help="Disable classical-only filter (include rapid/blitz/bullet games)",
    )
    p.add_argument(
        "--min-time-control",
        type=int,
        default=1500,
        help="Minimum estimated seconds (base + 40*inc) when TimeControl tag is present",
    )
    p.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable canonical move-sequence game deduplication",
    )
    p.add_argument(
        "--sampling",
        choices=("reservoir", "first"),
        default="reservoir",
        help="Game sampling strategy per file (default: reservoir)",
    )
    p.add_argument("--skip-opening-plies", type=int, default=0, help="Optional opening plies to skip per game")
    p.add_argument("--sample-rate", type=float, default=1.0, help="Position keep probability in (0, 1]")
    p.add_argument("--train-ratio", type=float, default=0.90, help="Fraction of games for train split")
    p.add_argument("--val-ratio", type=float, default=0.05, help="Fraction of games for val split")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling, split, and shard shuffling")
    p.add_argument("--game-order", action="store_true", help="Store each board once and reconstruct history at load time")
    p.add_argument(
        "--compact-board",
        action="store_true",
        help="Pack each board as 4 bits/square (32 B instead of 96 B bitboard); implies --game-order",
    )
    p.add_argument("--shard-size", type=int, default=65536, help="Positions per NPY shard")
    p.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of worker processes for parallel PGN parsing (0 = auto cpu_count, 1 = single-process)",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="Games per worker chunk when --num-workers > 1",
    )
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
        classical_only=not args.allow_fast_games,
        min_time_control=args.min_time_control,
        deduplicate_games=not args.no_dedup,
        sampling=args.sampling,
        skip_opening_plies=args.skip_opening_plies,
        sample_rate=args.sample_rate,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        shard_size=args.shard_size,
        game_order=args.game_order,
        compact_board=args.compact_board,
        num_workers=args.num_workers,
        chunk_size=args.chunk_size,
    )
    total_mb = sum(sp.size_bytes for sp in stats.splits.values()) / (1024 * 1024)
    print(
        f"\nDone! Kept {stats.games_kept:,} games "
        f"(scanned {stats.total_games_read:,}, eligible {stats.eligible_games_scanned:,}, "
        f"skipped non-classical={stats.skipped_non_classical:,}, "
        f"dup={stats.skipped_duplicate:,}, short={stats.skipped_short:,})."
    )
    for name, sp in stats.splits.items():
        print(
            f"  {name:5s}: {sp.games:6,d} games | {sp.positions:9,d} positions | "
            f"{sp.num_shards:3d} shards | {sp.size_bytes / (1024 * 1024):6.1f} MB "
            f"(L={sp.wdl_loss:,}, D={sp.wdl_draw:,}, W={sp.wdl_win:,})"
        )
    print(f"Total dataset size: {total_mb:.1f} MB | Metadata: {args.out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
