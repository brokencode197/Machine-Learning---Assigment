"""Memory-mapped Dataset classes for V1 (38 planes) and V2 (51 planes) training.

`ChessNumpyDataset` requires only NumPy (useful for verification/CPU tools).
`ChessDataset` subclasses `torch.utils.data.Dataset` and returns PyTorch tensors
ready for DataLoader training with `num_workers > 0` on Windows and Linux.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from chessnet.data.storage import RECORD_DTYPE, decode_record, open_split_memmap
from chessnet.encoding.planes import VersionType, get_num_planes

try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # pragma: no cover - allows running preprocessing/tests without torch
    torch = None  # type: ignore[assignment]
    _TorchDataset = object  # type: ignore[assignment,misc]


class ChessNumpyDataset:
    """Zero-RAM-overhead memmap dataset returning NumPy arrays / Python scalars."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        version: VersionType = "v2",
        ply_scale: float = 100.0,
        max_ply_norm: float = 2.0,
        dtype: np.dtype | type = np.float16,
    ) -> None:
        if version not in ("v1", "v2", "fx52", "lc0"):
            raise ValueError(f"version must be 'v1' or 'v2', got {version!r}")
        self.data_dir = Path(data_dir)
        self.split = split
        self.version: VersionType = version
        self.ply_scale = ply_scale
        self.max_ply_norm = max_ply_norm
        self.dtype = dtype
        self.num_planes = get_num_planes(version)

        from chessnet.data.storage import load_meta
        if load_meta(self.data_dir).get("record_itemsize_bytes") != RECORD_DTYPE.itemsize:
            raise ValueError("Dataset format changed; rerun preprocessing into a new directory.")
        bin_path = self.data_dir / f"{split}.bin"
        if not bin_path.exists():
            raise FileNotFoundError(f"Split file not found: {bin_path}")
        file_size = bin_path.stat().st_size
        if file_size % RECORD_DTYPE.itemsize != 0:
            raise ValueError(f"Corrupt split file: {bin_path}")
        self._length = file_size // RECORD_DTYPE.itemsize
        # Lazy-open memmap so DataLoader multiprocessing on Windows stays picklable
        self._mmap: np.memmap | None = None

    def _get_mmap(self) -> np.memmap:
        if self._mmap is None:
            self._mmap = open_split_memmap(self.data_dir, self.split)
        return self._mmap

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0:
            idx += self._length
        if not (0 <= idx < self._length):
            raise IndexError(f"Index {idx} out of range for split size {self._length}")
        rec = self._get_mmap()[idx]
        return decode_record(
            rec,
            version=self.version,
            ply_scale=self.ply_scale,
            max_ply_norm=self.max_ply_norm,
            dtype=self.dtype,
        )


class ChessDataset(_TorchDataset):
    """PyTorch Dataset returning `(planes, policy, wdl, value, plies_left)` dict.

    Returns a dictionary of tensors:
        - `planes`     : float16 tensor of shape `(38, 8, 8)` (v1) or `(51, 8, 8)` (v2)
        - `policy`     : int64 scalar in `[0, 4671]` (for CrossEntropyLoss)
        - `wdl`        : int64 scalar in `{0=Loss, 1=Draw, 2=Win}` (for WDL CrossEntropyLoss)
        - `value`      : float16 scalar in `{-1.0, 0.0, +1.0}` (for MSE value loss)
        - `plies_left` : float16 scalar (scaled remaining half-moves for WDLP head)
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        version: VersionType = "v2",
        ply_scale: float = 100.0,
        max_ply_norm: float = 2.0,
        dtype: "torch.dtype | None" = None,
    ) -> None:
        if torch is None:
            raise ImportError(
                "PyTorch is required for ChessDataset. "
                "Install torch or use ChessNumpyDataset for NumPy-only inspection."
            )
        self.torch_dtype = torch.float16 if dtype is None else dtype
        np_dtype = np.float16 if self.torch_dtype == torch.float16 else np.float32
        self._base = ChessNumpyDataset(
            data_dir=data_dir,
            split=split,
            version=version,
            ply_scale=ply_scale,
            max_ply_norm=max_ply_norm,
            dtype=np_dtype,
        )
        self.version = version
        self.num_planes = self._base.num_planes

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, idx: int) -> dict[str, "torch.Tensor"]:
        sample = self._base[idx]
        return {
            "planes": torch.from_numpy(sample["planes"]).to(self.torch_dtype),
            "policy": torch.tensor(sample["policy"], dtype=torch.long),
            "wdl": torch.tensor(sample["wdl"], dtype=torch.long),
            "value": torch.tensor(sample["value"], dtype=self.torch_dtype),
            "plies_left": torch.tensor(sample["plies_left"], dtype=self.torch_dtype),
        }
