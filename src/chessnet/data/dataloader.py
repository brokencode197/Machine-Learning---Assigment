"""I/O-optimized PyTorch DataLoader for large memmap chess datasets.

Key optimizations for >10 GB `.bin` datasets:
1. Block-level shuffling (`BlockShuffleSampler`): avoids random-access disk thrashing
   on large `np.memmap` files by shuffling contiguous blocks (matching
   `BufferedRecordWriter`'s 65,536-record blocks) for OS page-cache friendly reads.
2. `pin_memory=True` + `persistent_workers=True` + configurable `prefetch_factor`.
3. Async CUDA H2D prefetching (`non_blocking=True` on a dedicated `torch.cuda.Stream`
   with `record_stream`), overlapping CPU->GPU transfer of batch `t+1` with GPU
   compute on batch `t`.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from chessnet.data.dataset import ChessDataset
from chessnet.encoding.planes import VersionType


class BlockShuffleSampler(Sampler[int]):
    """Shuffles contiguous blocks of indices to keep `np.memmap` I/O mostly sequential."""

    def __init__(
        self,
        num_samples: int,
        block_size: int = 65536,
        shuffle_within_block: bool = True,
        seed: int = 42,
    ) -> None:
        if num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {num_samples}")
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        self.num_samples = num_samples
        self.block_size = block_size
        self.shuffle_within_block = shuffle_within_block
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        if self.num_samples == 0:
            return
        rng = np.random.default_rng(self.seed + self.epoch)
        num_blocks = (self.num_samples + self.block_size - 1) // self.block_size
        block_order = rng.permutation(num_blocks)

        for b_idx in block_order.tolist():
            start = b_idx * self.block_size
            end = min(start + self.block_size, self.num_samples)
            if self.shuffle_within_block:
                indices = start + rng.permutation(end - start)
                yield from indices.tolist()
            else:
                yield from range(start, end)


class _CudaPrefetcher:
    """Overlaps async H2D (`non_blocking=True`) transfer of next batch with GPU compute."""

    def __init__(self, loader: DataLoader[dict[str, torch.Tensor]], device: torch.device) -> None:
        self._loader_iter = iter(loader)
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._next_batch: dict[str, torch.Tensor] | None = None
        self._preload()

    def _preload(self) -> None:
        try:
            raw_batch = next(self._loader_iter)
        except StopIteration:
            self._next_batch = None
            return

        with torch.cuda.stream(self._stream):
            self._next_batch = {
                k: v.to(self._device, non_blocking=True)
                for k, v in raw_batch.items()
            }

    def __iter__(self) -> "_CudaPrefetcher":
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        if self._next_batch is None:
            raise StopIteration
        current_stream = torch.cuda.current_stream(self._device)
        current_stream.wait_stream(self._stream)
        batch = self._next_batch
        for tensor in batch.values():
            tensor.record_stream(current_stream)
        self._preload()
        return batch


class ChessDataLoader:
    """High-throughput DataLoader for `ChessDataset` with pinned-memory & CUDA prefetching.

    Example:
        ds = ChessDataset("data/kingbase_30k", split="train", version="v2")
        loader = ChessDataLoader(ds, batch_size=256, num_workers=4, device="cuda")
        for epoch in range(epochs):
            loader.set_epoch(epoch)
            for batch in loader:
                # batch["planes"] is already on GPU via non_blocking=True
                ...
    """

    def __init__(
        self,
        dataset: ChessDataset,
        batch_size: int = 256,
        shuffle: bool = True,
        block_shuffle: bool = True,
        block_size: int = 65536,
        num_workers: int = 4,
        prefetch_factor: int = 2,
        pin_memory: bool | None = None,
        persistent_workers: bool | None = None,
        drop_last: bool = False,
        device: str | torch.device | None = "auto",
        non_blocking: bool = True,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif device is None:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.use_cuda_prefetch = (self.device.type == "cuda") and non_blocking
        use_pin = (self.device.type == "cuda") if pin_memory is None else pin_memory
        use_persistent = (num_workers > 0) if persistent_workers is None else (persistent_workers and num_workers > 0)

        self.sampler: BlockShuffleSampler | None = None
        dl_shuffle = shuffle
        if shuffle and block_shuffle:
            effective_block = getattr(self.dataset, "shard_size", block_size) if block_size == 65536 else block_size
            self.sampler = BlockShuffleSampler(
                num_samples=len(self.dataset),
                block_size=effective_block,
                shuffle_within_block=True,
                seed=seed,
            )
            dl_shuffle = False

        dl_kwargs: dict[str, Any] = {
            "dataset": self.dataset,
            "batch_size": batch_size,
            "shuffle": dl_shuffle,
            "sampler": self.sampler,
            "num_workers": num_workers,
            "pin_memory": use_pin,
            "drop_last": drop_last,
        }
        if num_workers > 0:
            dl_kwargs["prefetch_factor"] = prefetch_factor
            dl_kwargs["persistent_workers"] = use_persistent

        self.loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(**dl_kwargs)

    @classmethod
    def from_dir(
        cls,
        data_dir: str | Path,
        split: str = "train",
        version: VersionType = "v2",
        **kwargs: Any,
    ) -> "ChessDataLoader":
        """Convenience constructor that builds `ChessDataset` and wraps it."""
        ds = ChessDataset(data_dir=data_dir, split=split, version=version)
        return cls(ds, **kwargs)

    def set_epoch(self, epoch: int) -> None:
        """Update block sampler seed for a new epoch."""
        if self.sampler is not None:
            self.sampler.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        if self.use_cuda_prefetch:
            return _CudaPrefetcher(self.loader, self.device)
        return iter(self.loader)
