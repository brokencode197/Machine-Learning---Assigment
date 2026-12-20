"""Warmed-up inference latency & throughput benchmarking (CHECKLIST_TRAIN.md)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import torch

from chessnet.models.network import ChessNet


@dataclass(frozen=True)
class LatencyRecord:
    model_name: str
    device: str
    precision: str
    batch_size: int
    ms_per_batch: float
    ms_per_position: float
    positions_per_sec: float
    peak_vram_mb: float | None


@torch.inference_mode()
def benchmark_model_latency(
    model: ChessNet,
    model_name: str,
    device_str: str,
    batch_sizes: Sequence[int] = (1, 16, 64),
    precision: str = "fp32",
    warmup_iters: int = 15,
    measure_iters: int = 60,
) -> list[LatencyRecord]:
    """Measure warmed-up forward-pass latency and throughput across batch sizes."""
    device = torch.device(device_str)
    is_cuda = device.type == "cuda"
    use_autocast = is_cuda and precision == "fp16"

    model = model.to(device)
    model.eval()
    records: list[LatencyRecord] = []

    for bs in batch_sizes:
        x = torch.randn(bs, model.input_channels, 8, 8, device=device, dtype=torch.float32)

        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        # Warm-up
        for _ in range(warmup_iters):
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
                _ = model(x)
        if is_cuda:
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(measure_iters):
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
                _ = model(x)
        if is_cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        ms_per_batch = (elapsed / measure_iters) * 1000.0
        ms_per_pos = ms_per_batch / bs
        pos_per_sec = (bs * measure_iters) / max(elapsed, 1e-9)
        peak_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if is_cuda
            else None
        )

        records.append(
            LatencyRecord(
                model_name=model_name,
                device=device_str,
                precision=precision,
                batch_size=bs,
                ms_per_batch=ms_per_batch,
                ms_per_position=ms_per_pos,
                positions_per_sec=pos_per_sec,
                peak_vram_mb=peak_mb,
            )
        )

    return records
