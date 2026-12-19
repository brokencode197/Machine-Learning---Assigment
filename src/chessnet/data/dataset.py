"""Memory-mapped NPY-sharded Dataset classes for Lc0 (112) and FX (51) training.

`ChessNumpyDataset` requires only NumPy (useful for verification/inspection).
`ChessDataset` subclasses `torch.utils.data.Dataset` and follows the output contract
in `README_DATA.md`:
    - `planes`     : float32 tensor of shape `(112, 8, 8)` (`lc0`) or `(51, 8, 8)` (`v2`)
    - `policy`     : int64 scalar in `[0, 4671]`
    - `wdl`        : int64 scalar in `{0=Loss, 1=Draw, 2=Win}`
    - `value`      : float32 scalar in `{-1.0, 0.0, +1.0}` (for MSE metric / losses.py)
    - `plies_left` : float32 scalar (normalized remaining half-moves)
    - `legal_mask` : bool tensor of shape `(4672,)`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from chessnet.data.storage import (
    RECORD_DTYPE,
    GAME_RECORD_DTYPE,
    GAME_STORAGE_FORMAT,
    PACKED_GAME_RECORD_DTYPE,
    PACKED_GAME_STORAGE_FORMAT,
    STORAGE_FORMAT,
    ShardedSplitReader,
    decode_record,
    load_meta,
)
from chessnet.encoding.planes import VersionType, get_num_planes

try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # pragma: no cover - allows running preprocessing/tests without torch
    torch = None  # type: ignore[assignment]
    _TorchDataset = object  # type: ignore[assignment,misc]


class ChessNumpyDataset:
    """Zero-RAM-overhead NPY-sharded memmap dataset returning NumPy arrays / scalars."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        version: VersionType = "v2",
        ply_scale: float = 100.0,
        max_ply_norm: float = 2.0,
        dtype: np.dtype | type = np.float32,
        return_legal_mask: bool = True,
    ) -> None:
        if version not in ("v1", "v2", "fx52", "lc0"):
            raise ValueError(
                f"version must be 'lc0', 'v2', 'v1', or 'fx52', got {version!r}"
            )
        self.data_dir = Path(data_dir)
        self.split = split
        self.version: VersionType = version
        self.ply_scale = ply_scale
        self.max_ply_norm = max_ply_norm
        self.dtype = dtype
        self.return_legal_mask = return_legal_mask
        self.num_planes = get_num_planes(version)

        meta = load_meta(self.data_dir)
        fmt = meta.get("storage_format")
        self.game_order = fmt in (GAME_STORAGE_FORMAT, PACKED_GAME_STORAGE_FORMAT)
        if fmt == PACKED_GAME_STORAGE_FORMAT:
            record_dtype = PACKED_GAME_RECORD_DTYPE
        elif fmt == GAME_STORAGE_FORMAT:
            record_dtype = GAME_RECORD_DTYPE
        else:
            record_dtype = RECORD_DTYPE
        if fmt not in (STORAGE_FORMAT, GAME_STORAGE_FORMAT, PACKED_GAME_STORAGE_FORMAT) or (
            meta.get("record_itemsize_bytes") != record_dtype.itemsize
        ):
            raise ValueError(
                f"Dataset format mismatch in {self.data_dir}: expected "
                f"a supported shard format and its matching record size, got "
                f"{meta.get('storage_format')} ({meta.get('record_itemsize_bytes')}B). "
                "Rerun preprocessing into a new directory."
            )
        self.shard_size: int = int(meta.get("shard_size", 65536))
        self._reader = ShardedSplitReader(self.data_dir, self.split, record_dtype)
        expected = meta["stats"]["splits"][split]["positions"]
        if len(self._reader) != expected:
            raise ValueError(f"{split} split has {len(self._reader)} records, metadata declares {expected}")

    def __len__(self) -> int:
        return len(self._reader)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        history = None
        if self.game_order:
            rec, legal_idx, history = self._reader.get_game_record(idx, self.version)
        else:
            rec, legal_idx = self._reader.get_raw(idx)
        return decode_record(
            rec,
            version=self.version,
            ply_scale=self.ply_scale,
            max_ply_norm=self.max_ply_norm,
            dtype=self.dtype,
            legal_indices=legal_idx if self.return_legal_mask else None,
            history_bb=history,
        )


class ChessDataset(_TorchDataset):
    """PyTorch Dataset matching `README_DATA.md` output contract and `scripts/train.py`.

    Returns a dictionary of tensors:
        - `planes`     : float32 `(112, 8, 8)` (`lc0`) or `(51, 8, 8)` (`v2`)
        - `policy`     : int64 scalar in `[0, 4671]`
        - `wdl`        : int64 scalar in `{0=Loss, 1=Draw, 2=Win}`
        - `value`      : float32 scalar in `{-1.0, 0.0, +1.0}`
        - `plies_left` : float32 scalar (normalized remaining half-moves)
        - `legal_mask` : bool `(4672,)` marking legal moves (`True`)
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        version: VersionType = "v2",
        ply_scale: float = 100.0,
        max_ply_norm: float = 2.0,
        dtype: "torch.dtype | None" = None,
        return_legal_mask: bool = True,
    ) -> None:
        if torch is None:
            raise ImportError(
                "PyTorch is required for ChessDataset. "
                "Install torch or use ChessNumpyDataset for NumPy-only inspection."
            )
        self.torch_dtype = torch.float32 if dtype is None else dtype
        np_dtype = np.float16 if self.torch_dtype == torch.float16 else np.float32
        self._base = ChessNumpyDataset(
            data_dir=data_dir,
            split=split,
            version=version,
            ply_scale=ply_scale,
            max_ply_norm=max_ply_norm,
            dtype=np_dtype,
            return_legal_mask=return_legal_mask,
        )
        self.version = version
        self.num_planes = self._base.num_planes
        self.shard_size = self._base.shard_size
        self.return_legal_mask = return_legal_mask

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, idx: int) -> dict[str, "torch.Tensor"]:
        sample = self._base[idx]
        out: dict[str, "torch.Tensor"] = {
            "planes": torch.from_numpy(sample["planes"]).to(self.torch_dtype),
            "policy": torch.tensor(sample["policy"], dtype=torch.long),
            "wdl": torch.tensor(sample["wdl"], dtype=torch.long),
            "value": torch.tensor(sample["value"], dtype=self.torch_dtype),
            "plies_left": torch.tensor(sample["plies_left"], dtype=self.torch_dtype),
        }
        if self.return_legal_mask:
            out["legal_mask"] = torch.from_numpy(sample["legal_mask"])
        return out
