"""Compact binary record format for chess positions.

Each position is stored as a fixed 965-byte record containing all canonical
piece bitboards, single-square indices (EP, last 8 moves, checkers), scalar
flags, raw integer features, and training targets.
This single representation reconstructs BOTH:
- Input V1.0 (38 planes, without `is960`)
- Input V2.0 (51 planes, without `is960`)
without duplicating preprocessed files on disk (~965 MB per 1M positions).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from chessnet.encoding.planes import VersionType, decode_planes_from_raw

# 965 bytes per position (~965 MB per 1M positions)
RECORD_DTYPE = np.dtype(
    [
        ("pieces_bb", "<u8", (12,)),       # 96 B: P1(6) + P2(6) piece bitboards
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
        ("plies_left", "<u2"),             # 2 B: remaining half-moves until game end
        ("lc0_bits", "<u8", (104,)),
    ]
)

assert RECORD_DTYPE.itemsize == 965


def decode_record(
    rec: np.void,
    version: VersionType = "v2",
    ply_scale: float = 100.0,
    max_ply_norm: float = 2.0,
    dtype: np.dtype | type = np.float16,
) -> dict[str, np.ndarray | int | float]:
    """Decode one `RECORD_DTYPE` element into input planes and training targets."""
    if version == "lc0":
        from chessnet.encoding.planes import bitboards_to_planes
        planes = np.zeros((112,8,8), dtype=dtype)
        planes[:104] = bitboards_to_planes(rec["lc0_bits"], dtype=dtype)
        flags = int(rec["flags"])
        planes[104:108] = np.asarray([(flags>>4)&1,(flags>>3)&1,(flags>>6)&1,(flags>>5)&1])[:,None,None]
        planes[108] = 1-((flags>>2)&1)
        planes[109] = min(int(rec["halfmove"]),100)/100
        planes[111] = 1
    else:
        planes = decode_planes_from_raw(
        pieces_bb=rec["pieces_bb"],
        ep_sq=int(rec["ep_sq"]),
        last_moves_sq=rec["last_moves_sq"],
        checkers_sq=rec["checkers_sq"],
        flags=int(rec["flags"]),
        fullmove_number=int(rec["fullmove"]),
        halfmove_clock=int(rec["halfmove"]),
        p1_mat_count=rec["p1_mat_count"],
        p1_mat_diff=rec["p1_mat_diff"],
        version="v2" if version == "fx52" else version,
        dtype=dtype,
    )
        if version == "fx52":
            planes = np.concatenate((planes[:36], np.zeros((1,8,8), dtype=dtype), planes[36:]))
    wdl = int(rec["wdl"])
    value = float(wdl - 1)  # 0 -> -1.0 (Loss), 1 -> 0.0 (Draw), 2 -> +1.0 (Win)
    raw_plies = float(rec["plies_left"])
    plies_target = (
        float(min(raw_plies / ply_scale, max_ply_norm))
        if ply_scale > 0
        else raw_plies
    )
    return {
        "planes": planes,
        "policy": int(rec["policy"]),
        "wdl": wdl,
        "value": value,
        "plies_left": plies_target,
    }


def open_split_memmap(data_dir: str | Path, split: str) -> np.memmap:
    """Open `<data_dir>/<split>.bin` as a read-only zero-RAM-overhead memmap."""
    bin_path = Path(data_dir) / f"{split}.bin"
    if not bin_path.exists():
        raise FileNotFoundError(f"Split file not found: {bin_path}")
    file_size = bin_path.stat().st_size
    if file_size == 0:
        return np.empty(0, dtype=RECORD_DTYPE)  # type: ignore[return-value]
    if file_size % RECORD_DTYPE.itemsize != 0:
        raise ValueError(
            f"Corrupt split file {bin_path}: size {file_size} not divisible by {RECORD_DTYPE.itemsize}"
        )
    count = file_size // RECORD_DTYPE.itemsize
    return np.memmap(bin_path, dtype=RECORD_DTYPE, mode="r", shape=(count,))


def load_meta(data_dir: str | Path) -> dict[str, Any]:
    """Load `meta.json` produced by `preprocess.py`."""
    meta_path = Path(data_dir) / "meta.json"
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


class BufferedRecordWriter:
    """Writes `RECORD_DTYPE` entries to a binary file with optional in-buffer shuffling."""

    def __init__(
        self,
        path: Path,
        buffer_size: int = 65536,
        shuffle_seed: int | None = None,
    ) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = path.open("wb")
        self._buf = np.empty(buffer_size, dtype=RECORD_DTYPE)
        self._buf_len = 0
        self._rng = (
            np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        )
        self.total_written = 0

    def append_many(self, records: np.ndarray) -> None:
        n = len(records)
        if n == 0:
            return
        idx = 0
        while idx < n:
            space = len(self._buf) - self._buf_len
            take = min(space, n - idx)
            self._buf[self._buf_len : self._buf_len + take] = records[idx : idx + take]
            self._buf_len += take
            idx += take
            if self._buf_len == len(self._buf):
                self.flush()

    def flush(self) -> None:
        if self._buf_len == 0:
            return
        view = self._buf[: self._buf_len]
        if self._rng is not None:
            self._rng.shuffle(view)
        self._fp.write(view.tobytes())
        self.total_written += self._buf_len
        self._buf_len = 0

    def close(self) -> None:
        self.flush()
        self._fp.close()

    def __enter__(self) -> "BufferedRecordWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
