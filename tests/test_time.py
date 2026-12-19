import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from chessnet.data import RECORD_DTYPE, ChessDataLoader, ChessDataset  # noqa: E402
from chessnet.encoding.policy_map import POLICY_SIZE  # noqa: E402
from chessnet.models.network import build_model  # noqa: E402


def create_dummy_bin(out_dir: Path, num_positions: int = 10000, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    arr = np.zeros(num_positions, dtype=RECORD_DTYPE)
    arr["pieces_bb"][:, 0] = np.uint64(0x000000000000FF00)  # P1 pawns
    arr["pieces_bb"][:, 6] = np.uint64(0x00FF000000000000)  # P2 pawns
    arr["policy"] = rng.integers(0, POLICY_SIZE, size=num_positions, dtype=np.uint16)
    arr["wdl"] = rng.integers(0, 3, size=num_positions, dtype=np.uint8)
    arr["plies_left"] = rng.integers(1, 120, size=num_positions, dtype=np.uint16)
    (out_dir / "train.bin").write_bytes(arr.tobytes())
    (out_dir / "meta.json").write_text(
        json.dumps({"record_itemsize_bytes": RECORD_DTYPE.itemsize}),
        encoding="utf-8",
    )


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    planes = batch["planes"]
    policy_target = batch["policy"]
    wdl_target = batch["wdl"]
    plies_target = batch["plies_left"]

    policy_logits, out = model(planes)
    pol_loss = F.cross_entropy(policy_logits.float(), policy_target)
    wdl_loss = F.cross_entropy(out.wdl_logits.float(), wdl_target)
    ply_loss = F.mse_loss(out.plies_left.float(), plies_target.float())
    loss = pol_loss + wdl_loss + 0.5 * ply_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss


def main() -> None:
    num_positions = 10000
    batch_size = 256
    warmup_steps = 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(version="v2", head="wdlp", channels=128, blocks=6).to(device).half()
    if device.type == "cuda" and hasattr(torch, "compile"):
        model = torch.compile(model)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, eps=1e-4, weight_decay=1e-4)

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        create_dummy_bin(data_dir, num_positions=num_positions)

        ds = ChessDataset(data_dir, split="train", version="v2")
        loader = ChessDataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            block_shuffle=True,
            num_workers=4,
            prefetch_factor=2,
            device=device,
            non_blocking=True,
        )

        # Warmup 10 steps (includes torch.compile compilation)
        loader.set_epoch(0)
        it = iter(loader)
        for step in range(warmup_steps):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            _ = train_step(model, optimizer, batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        # Measure 1 full epoch over 10,000 positions
        loader.set_epoch(1)
        total_samples = 0
        num_batches = 0
        t0 = time.perf_counter()
        for batch in loader:
            loss = train_step(model, optimizer, batch)
            total_samples += batch["planes"].shape[0]
            num_batches += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        print(f"Device: {device} | dtype: float16 + torch.compile")
        print(f"Positions: {total_samples:,} | Batch size: {batch_size} | Batches: {num_batches}")
        print(f"Total epoch time: {elapsed:.3f} s")
        print(f"Avg time/batch:   {elapsed * 1000 / max(1, num_batches):.2f} ms")
        print(f"Throughput:       {total_samples / max(1e-6, elapsed):,.0f} positions/s")
        print(f"Last loss:        {loss.item():.4f}")


if __name__ == "__main__":
    main()
