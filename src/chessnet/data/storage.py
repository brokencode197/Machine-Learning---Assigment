"""NPY-sharded compact storage for Lc0 (112), FX (51), and CSR legal move masks.

Each split (`train/`, `val/`, `test/`) is stored as memory-mappable `.npy` shards:
    <out_dir>/
    ├── metadata.json
    ├── train/
    │   ├── shard_0000_records.npy        # structured RECORD_DTYPE (806 B/sample)
    │   ├── shard_0000_legal_indices.npy  # uint16 CSR legal move indices (~70 B/sample)
    │   ├── shard_0000_legal_offsets.npy  # uint32 CSR offsets (len = N + 1)
    │   └── ...
    ├── val/
    └── test/

Design properties:
- Opened via `np.load(..., mmap_mode="r")` with near-zero RAM footprint.
- Single dataset serves BOTH Lc0 (112 planes) and FX (51 planes) with identical
  sample IDs, splits, labels, and legal move masks (no bitboard duplication).
- Keeps compact integer/bitboard representation on disk; converts to `float16`
  (default) or `float32` only when decoding samples for training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chessnet.encoding.planes import (
    VersionType,
    decode_lc0_from_raw,
    decode_planes_from_raw,
)
from chessnet.encoding.policy_map import decode_legal_mask

DATASET_VERSION = "2.0-npy-shards"
STORAGE_FORMAT = "npy_shards_bitboard_csr_legal"

# 806 bytes per sample (zero duplication between Lc0 history_bb[0] and FX pieces)
RECORD_DTYPE = np.dtype(
    [
        ("history_bb", "<u8", (8, 12)),    # 768 B: 8 timesteps x (6 P1 + 6 P2) bitboards
        ("history_reps", "u1"),            # 1 B: bit h = rep>=2 at timestep t-h
        ("ep_sq", "u1"),                   # 1 B: oriented en-passant square (255=none)
        ("last_moves_sq", "u1", (16,)),    # 16 B: oriented origin/target for last 8 moves (255=none)
        ("checkers_sq", "u1", (2,)),       # 2 B: up to 2 oriented checker squares (255=none)
        ("flags", "u1"),                   # 1 B: rep1, rep2, is_white, castling(4), ocb
        ("fullmove", "u1"),                # 1 B: UCI fullmove number (capped at 255)
        ("halfmove", "u1"),                # 1 B: FEN halfmove clock (no-progress)
        ("p1_mat_count", "i1", (5,)),      # 5 B: P1 count {P, N, B, R, Q}
        ("p1_mat_diff", "i1", (5,)),       # 5 B: P1 - P2 count {P, N, B, R, Q}
        ("policy", "<u2"),                 # 2 B: AlphaZero move index in [0, 4671]
        ("wdl", "u1"),                     # 1 B: 0=Loss, 1=Draw, 2=Win (P1 perspective)
        ("plies_left", "<u2"),             # 2 B: raw remaining half-moves until game end
    ]
)

assert RECORD_DTYPE.itemsize == 806

GAME_STORAGE_FORMAT = "npy_game_order_bitboard_csr_legal_v1"
GAME_RECORD_DTYPE = np.dtype([
    ("board_bb", "<u8", (12,)),
    ("history_length", "u1"),
    *RECORD_DTYPE.descr[1:],
])

PACKED_GAME_STORAGE_FORMAT = "npy_game_order_packed4_csr_legal_v1"
PACKED_GAME_RECORD_DTYPE = np.dtype([
    ("board_packed", "u1", (32,)),
    ("history_length", "u1"),
    *RECORD_DTYPE.descr[1:],
])

assert GAME_RECORD_DTYPE.itemsize == 135
assert PACKED_GAME_RECORD_DTYPE.itemsize == 71


def pack_bitboards_4bit(bitboards: np.ndarray) -> np.ndarray:
    """Pack `(..., 12)` uint64 bitboards into `(..., 32)` uint8 (4 bits per square).

    Each square nibble stores `0` for empty, or `1..12` for piece plane index `0..11` + 1.
    Even squares occupy the low nibble; odd squares occupy the high nibble.
    """
    bb = np.ascontiguousarray(bitboards, dtype="<u8")
    orig_shape = bb.shape[:-1]
    flat = bb.reshape(-1, 12)
    n = flat.shape[0]
    bits = np.unpackbits(flat.view(np.uint8), axis=1, bitorder="little").reshape(n, 12, 64)
    codes = np.zeros((n, 64), dtype=np.uint8)
    for plane_idx in range(12):
        codes += bits[:, plane_idx, :] * np.uint8(plane_idx + 1)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8, copy=False)
    return packed.reshape(*orig_shape, 32)


def unpack_bitboards_4bit(packed: np.ndarray) -> np.ndarray:
    """Unpack `(..., 32)` uint8 (4 bits per square) back to `(..., 12)` uint64 bitboards."""
    arr = np.asarray(packed, dtype=np.uint8)
    orig_shape = arr.shape[:-1]
    flat = arr.reshape(-1, 32)
    n = flat.shape[0]
    codes = np.empty((n, 64), dtype=np.uint8)
    codes[:, 0::2] = flat & 0x0F
    codes[:, 1::2] = flat >> 4
    bits = np.zeros((n, 12, 64), dtype=np.uint8)
    for plane_idx in range(12):
        bits[:, plane_idx, :] = (codes == (plane_idx + 1))
    packed_bytes = np.packbits(bits, axis=2, bitorder="little")
    bb = np.ascontiguousarray(packed_bytes).view("<u8").reshape(n, 12)
    return bb.reshape(*orig_shape, 12)


def flip_player(bitboards: np.ndarray) -> np.ndarray:
    """Mirror ranks and exchange the two six-piece groups (an involution)."""
    return np.concatenate((bitboards[..., 6:], bitboards[..., :6]), axis=-1).byteswap()


def decode_record(
    rec: np.void,
    version: VersionType = "v2",
    ply_scale: float = 100.0,
    max_ply_norm: float = 2.0,
    dtype: np.dtype | type = np.float16,
    legal_indices: np.ndarray | None = None,
    history_bb: np.ndarray | None = None,
) -> dict[str, Any]:
    """Decode one `RECORD_DTYPE` element into input planes, labels, and optional legal mask."""
    if history_bb is None:
        history_bb = rec["history_bb"]
    if version == "lc0":
        planes = decode_lc0_from_raw(
            history_bb=history_bb,
            history_reps=int(rec["history_reps"]),
            flags=int(rec["flags"]),
            halfmove_clock=int(rec["halfmove"]),
            dtype=dtype,
        )
    else:
        planes = decode_planes_from_raw(
            pieces_bb=history_bb[0],
            ep_sq=int(rec["ep_sq"]),
            last_moves_sq=rec["last_moves_sq"],
            checkers_sq=rec["checkers_sq"],
            flags=int(rec["flags"]),
            fullmove_number=int(rec["fullmove"]),
            halfmove_clock=int(rec["halfmove"]),
            p1_mat_count=rec["p1_mat_count"],
            p1_mat_diff=rec["p1_mat_diff"],
            version=version,
            dtype=dtype,
        )

    wdl = int(rec["wdl"])
    value = float(wdl - 1)  # 0 -> -1.0 (Loss), 1 -> 0.0 (Draw), 2 -> +1.0 (Win)
    raw_plies = float(rec["plies_left"])
    plies_target = (
        float(min(raw_plies / ply_scale, max_ply_norm))
        if ply_scale > 0
        else raw_plies
    )

    out: dict[str, Any] = {
        "planes": planes,
        "policy": int(rec["policy"]),
        "wdl": wdl,
        "value": value,
        "plies_left": plies_target,
    }
    if legal_indices is not None:
        out["legal_mask"] = decode_legal_mask(legal_indices)
    return out


def load_meta(data_dir: str | Path) -> dict[str, Any]:
    """Load `metadata.json` (or legacy `meta.json`) from a processed dataset directory."""
    base = Path(data_dir)
    for name in ("metadata.json", "meta.json"):
        meta_path = base / name
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(f"No metadata.json (or meta.json) found in {base}")


def discover_split_shards(data_dir: str | Path, split: str) -> list[tuple[Path, Path, Path]]:
    """Return sorted list of `(records_npy, legal_indices_npy, legal_offsets_npy)` for a split."""
    split_dir = Path(data_dir) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    record_files = sorted(split_dir.glob("shard_*_records.npy"))
    shards: list[tuple[Path, Path, Path]] = []
    for rec_path in record_files:
        prefix = rec_path.name[: -len("_records.npy")]
        idx_path = split_dir / f"{prefix}_legal_indices.npy"
        off_path = split_dir / f"{prefix}_legal_offsets.npy"
        if not idx_path.exists() or not off_path.exists():
            raise FileNotFoundError(
                f"Incomplete shard {prefix!r} in {split_dir}: missing legal_indices or legal_offsets"
            )
        shards.append((rec_path, idx_path, off_path))
    return shards


@dataclass(frozen=True)
class ShardInfo:
    records_path: Path
    legal_indices_path: Path
    legal_offsets_path: Path
    num_samples: int


class ShardedSplitReader:
    """Lazy `np.load(..., mmap_mode='r')` reader across all NPY shards of a split.

    Safe for PyTorch `DataLoader(num_workers > 0)` multiprocessing on Windows because
    memmaps are opened lazily inside each worker process.
    """

    def __init__(self, data_dir: str | Path, split: str, record_dtype: np.dtype = RECORD_DTYPE) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        raw_shards = discover_split_shards(self.data_dir, split)

        infos: list[ShardInfo] = []
        starts: list[int] = []
        ends: list[int] = []
        cursor = 0

        for rec_path, idx_path, off_path in raw_shards:
            # Read shape via memmap header without loading data into RAM
            rec_mm = np.load(rec_path, mmap_mode="r")
            if rec_mm.dtype != record_dtype:
                raise ValueError(
                    f"Shard {rec_path} dtype mismatch: expected {record_dtype.itemsize}B, "
                    f"got {rec_mm.dtype.itemsize}B. Re-run preprocessing."
                )
            n = int(rec_mm.shape[0])
            del rec_mm
            infos.append(ShardInfo(rec_path, idx_path, off_path, n))
            starts.append(cursor)
            cursor += n
            ends.append(cursor)

        self.shards = infos
        self._shard_starts = np.asarray(starts, dtype=np.int64)
        self._shard_ends = np.asarray(ends, dtype=np.int64)
        self._length = cursor
        self._mmaps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None

    def _ensure_open(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self._mmaps is None:
            self._mmaps = [
                (
                    np.load(s.records_path, mmap_mode="r"),
                    np.load(s.legal_indices_path, mmap_mode="r"),
                    np.load(s.legal_offsets_path, mmap_mode="r"),
                )
                for s in self.shards
            ]
        return self._mmaps

    def __len__(self) -> int:
        return self._length

    def _locate(self, idx: int) -> tuple[np.ndarray, int, np.ndarray]:
        if idx < 0:
            idx += self._length
        if not (0 <= idx < self._length):
            raise IndexError(f"Index {idx} out of range for split size {self._length}")

        shard_idx = int(np.searchsorted(self._shard_ends, idx, side="right"))
        local_idx = idx - int(self._shard_starts[shard_idx])
        rec_mm, idx_mm, off_mm = self._ensure_open()[shard_idx]
        start = int(off_mm[local_idx])
        end = int(off_mm[local_idx + 1])
        return rec_mm, local_idx, idx_mm[start:end]

    def get_raw(self, idx: int) -> tuple[np.void, np.ndarray]:
        records, local, legal = self._locate(idx)
        return records[local], legal

    def get_game_record(self, idx: int, version: VersionType) -> tuple[np.void, np.ndarray, np.ndarray]:
        records, local, legal = self._locate(idx)
        rec = records[local]
        length = int(rec["history_length"]) if version == "lc0" else 1
        if "board_packed" in records.dtype.names:
            boards = unpack_bitboards_4bit(records["board_packed"][local + 1 - length : local + 1][::-1])
        else:
            boards = records["board_bb"][local + 1 - length : local + 1][::-1]
        if not (int(rec["flags"]) & 4):
            boards = flip_player(boards)
        if version == "lc0" and length < 8:
            padded = np.zeros((8, 12), dtype=np.uint64)
            padded[:length] = boards
            boards = padded
        return rec, legal, boards


class ShardedSplitWriter:
    """Write CSR legal moves with shuffled samples or game-ordered compact records."""

    def __init__(
        self,
        split_dir: Path,
        shard_size: int = 65536,
        shuffle_seed: int | None = None,
        game_order: bool = False,
        compact_board: bool = False,
    ) -> None:
        if shard_size < 1:
            raise ValueError(f"shard_size must be >= 1, got {shard_size}")
        if compact_board and not game_order:
            raise ValueError("compact_board requires game_order=True")
        self.split_dir = split_dir
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.game_order = game_order
        self.compact_board = compact_board
        self.shard_size = shard_size
        self._rng = (
            np.random.default_rng(shuffle_seed) if shuffle_seed is not None and not game_order else None
        )

        self._rec_buf: list[np.ndarray] = []
        self._legal_chunks: list[np.ndarray] = []
        self._buf_count = 0
        self.num_shards = 0
        self.total_written = 0
        self.total_bytes = 0

    def append_game(
        self,
        records: np.ndarray,
        legal_lists: list[np.ndarray],
    ) -> None:
        """Append all positions of a game, flushing full shards automatically."""
        n = len(records)
        if n == 0:
            return
        if len(legal_lists) != n:
            raise ValueError("records and legal_lists length mismatch")

        if self.game_order:
            # Whole games stay together, including games longer than the shard target.
            if self._buf_count + n > self.shard_size:
                self.flush()
            out_dtype = PACKED_GAME_RECORD_DTYPE if self.compact_board else GAME_RECORD_DTYPE
            compact = np.empty(n, dtype=out_dtype)
            for name in RECORD_DTYPE.names[1:]:
                compact[name] = records[name]
            board_bb = records["history_bb"][:, 0].copy()
            black = (records["flags"] & 4) == 0
            board_bb[black] = flip_player(board_bb[black])
            if self.compact_board:
                compact["board_packed"] = pack_bitboards_4bit(board_bb)
            else:
                compact["board_bb"] = board_bb
            compact["history_length"] = np.minimum(np.arange(1, n + 1), 8)
            self._rec_buf.append(compact)
            self._legal_chunks.extend(legal_lists)
            self._buf_count += n
            return

        idx = 0
        while idx < n:
            space = self.shard_size - self._buf_count
            take = min(space, n - idx)
            self._rec_buf.append(records[idx : idx + take])
            self._legal_chunks.extend(legal_lists[idx : idx + take])
            self._buf_count += take
            idx += take
            if self._buf_count >= self.shard_size:
                self.flush()

    def flush(self) -> None:
        if self._buf_count == 0:
            return

        rec_arr = np.concatenate(self._rec_buf, axis=0)
        legal_list = self._legal_chunks
        n = len(rec_arr)

        if self._rng is not None and n > 1:
            perm = self._rng.permutation(n)
            rec_arr = rec_arr[perm]
            legal_list = [legal_list[i] for i in perm.tolist()]

        lengths = np.fromiter((len(x) for x in legal_list), dtype=np.uint32, count=n)
        offsets = np.empty(n + 1, dtype=np.uint32)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        total_legal = int(offsets[-1])
        legal_indices = (
            np.concatenate(legal_list, axis=0).astype(np.uint16, copy=False)
            if total_legal > 0
            else np.empty(0, dtype=np.uint16)
        )

        prefix = f"shard_{self.num_shards:04d}"
        rec_path = self.split_dir / f"{prefix}_records.npy"
        idx_path = self.split_dir / f"{prefix}_legal_indices.npy"
        off_path = self.split_dir / f"{prefix}_legal_offsets.npy"

        np.save(rec_path, rec_arr)
        np.save(idx_path, legal_indices)
        np.save(off_path, offsets)

        self.total_bytes += (
            rec_path.stat().st_size
            + idx_path.stat().st_size
            + off_path.stat().st_size
        )
        self.num_shards += 1
        self.total_written += n
        self._rec_buf.clear()
        self._legal_chunks.clear()
        self._buf_count = 0

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> "ShardedSplitWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
