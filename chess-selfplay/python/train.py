"""Streaming Micro-Iteration Self-Play & Training Loop (Local & Colab Ready)."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm

# Allow running both as `python python/train.py` and `python -m python.train`
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from python.model_adapter import build_adapter  # noqa: E402
from python.replay_buffer import DynamicReplayBuffer  # noqa: E402
from python.self_play import PingPongSelfPlayRunner  # noqa: E402


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_precision(precision_cfg: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Select AMP dtype and GradScaler usage automatically.

    - BF16 (no GradScaler) when CUDA supports bfloat16 (RTX 30xx/40xx, L4, A100).
    - FP16 + GradScaler on older CUDA GPUs (e.g. Colab T4).
    - FP32 (no autocast) on CPU.
    """
    if device.type != "cuda":
        return None, False
    p = precision_cfg.lower()
    if p == "fp32":
        return None, False
    if p == "bf16":
        return torch.bfloat16, False
    if p == "fp16":
        return torch.float16, True
    if p == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True
    raise ValueError(f"Unknown precision setting: {precision_cfg!r}")


def lr_for_step(step: int, base_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps and warmup_steps > 0:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def save_training_checkpoint(
    ckpt_dir: Path,
    adapter,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    replay_buffer: DynamicReplayBuffer,
    state: dict[str, Any],
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_path = ckpt_dir / "latest_model.pt"
    buf_path = ckpt_dir / "latest_buffer.npz"
    trainer_path = ckpt_dir / "latest_trainer.pt"

    adapter.save_checkpoint(model_path, extra={"iteration": state["iteration"], "global_step": state["global_step"]})
    replay_buffer.save(buf_path)

    tmp_trainer = ckpt_dir / "latest_trainer.pt.tmp"
    payload = {
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "state": state,
    }
    torch.save(payload, tmp_trainer)
    os.replace(tmp_trainer, trainer_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="KataGo Chess Self-Play & Training")
    parser.add_argument("--config", type=str, default=str(_ROOT_DIR / "python" / "config.yaml"))
    parser.add_argument("--adapter", type=str, default=None, help="mock | dummy_resnet | chessnet | custom")
    parser.add_argument("--model-config", type=str, default=None, help="Optional ChessNet YAML (e.g. ../config/m4.yaml)")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in checkpoint-dir if present")
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Initialize model weights from a pretrained checkpoint (.pt) and start fresh self-play/optimizer/buffer",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    parser.add_argument("--max-iters", type=int, default=None, help="Override training.micro_iterations")
    parser.add_argument("--games-per-iter", type=int, default=None, help="Override training.games_per_iter")
    parser.add_argument("--updates-per-iter", type=int, default=None, help="Override training.updates_per_iter")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on adapter.model")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    tcfg = cfg.get("training", {})
    rcfg = cfg.get("replay_buffer", {})
    ecfg = cfg.get("engine", {})
    pcfg = cfg.get("paths", {})

    adapter_name = args.adapter or cfg.get("model", {}).get("adapter", "dummy_resnet")
    if args.model_config is not None:
        cfg.setdefault("model", {})["model_config_path"] = args.model_config
    ckpt_dir = Path(args.checkpoint_dir or pcfg.get("checkpoint_dir", "checkpoints"))
    max_iters = int(args.max_iters if args.max_iters is not None else tcfg.get("micro_iterations", 1000))
    games_per_iter = int(args.games_per_iter if args.games_per_iter is not None else tcfg.get("games_per_iter", 16))
    updates_per_iter = int(args.updates_per_iter if args.updates_per_iter is not None else tcfg.get("updates_per_iter", 32))

    amp_dtype, use_scaler = resolve_precision(str(tcfg.get("precision", "auto")), device)
    print(
        f"[init] device={device} | adapter={adapter_name} | "
        f"amp_dtype={amp_dtype} | scaler={use_scaler} | ckpt_dir={ckpt_dir}"
    )

    # Build adapter and load initial weights BEFORE creating optimizer (so rebuilt ChessNet params bind cleanly)
    resuming = bool(args.resume and (ckpt_dir / "latest_trainer.pt").exists())
    if not resuming and args.init_from and adapter_name.lower() in ("chessnet", "custom"):
        init_payload = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if "model_config" in init_payload and args.model_config is None:
            cfg.setdefault("model", {})["chessnet_config"] = init_payload["model_config"]
    elif resuming and adapter_name.lower() in ("chessnet", "custom") and (ckpt_dir / "latest_model.pt").exists():
        res_payload = torch.load(ckpt_dir / "latest_model.pt", map_location="cpu", weights_only=False)
        if "model_config" in res_payload and args.model_config is None:
            cfg.setdefault("model", {})["chessnet_config"] = res_payload["model_config"]

    adapter = build_adapter(adapter_name, cfg, device)
    if not resuming and args.init_from:
        print(f"[init-from] Loading model weights from {args.init_from}...")
        adapter.load_checkpoint(args.init_from)

    if args.compile and hasattr(adapter, "model") and hasattr(torch, "compile"):
        adapter.model = torch.compile(adapter.model)
    params = list(adapter.parameters())
    base_lr = float(tcfg.get("lr", 1e-3))
    min_lr = float(tcfg.get("min_lr", 1e-5))
    warmup_steps = int(tcfg.get("warmup_steps", 200))
    total_lr_steps = int(tcfg.get("total_lr_steps", 20000))
    weight_decay = float(tcfg.get("weight_decay", 1e-4))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    batch_size = int(tcfg.get("batch_size", 256))
    min_buffer_samples = int(tcfg.get("min_buffer_samples", 256))
    ckpt_every = int(tcfg.get("checkpoint_every", 10))

    optimizer = (
        torch.optim.AdamW(params, lr=base_lr, weight_decay=weight_decay)
        if len(params) > 0
        else None
    )
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    replay_buffer = DynamicReplayBuffer(
        base_c=float(rcfg.get("base_c", 50000)),
        min_samples=int(rcfg.get("min_samples", 8192)),
        max_samples=int(rcfg.get("max_samples", 500000)),
        store_dtype=str(rcfg.get("store_dtype", "float16")),
        seed=int(ecfg.get("seed", 42)),
    )

    state = {"iteration": 0, "global_step": 0, "total_games": 0}
    if resuming:
        print(f"[resume] Loading checkpoint from {ckpt_dir}...")
        adapter.load_checkpoint(ckpt_dir / "latest_model.pt")
        trainer_payload = torch.load(ckpt_dir / "latest_trainer.pt", map_location="cpu", weights_only=False)
        if optimizer is not None and trainer_payload.get("optimizer") is not None:
            optimizer.load_state_dict(trainer_payload["optimizer"])
        if scaler is not None and trainer_payload.get("scaler") is not None:
            scaler.load_state_dict(trainer_payload["scaler"])
        state.update(trainer_payload.get("state", {}))
        if (ckpt_dir / "latest_buffer.npz").exists():
            replay_buffer.load(ckpt_dir / "latest_buffer.npz")
        print(
            f"[resume] Resumed at iter={state['iteration']}, global_step={state['global_step']}, "
            f"total_games={state['total_games']}, buffer_len={len(replay_buffer)}"
        )

    runner = PingPongSelfPlayRunner(ecfg, adapter, device=device, amp_dtype=amp_dtype)

    start_iter = int(state["iteration"])
    pbar = tqdm(range(start_iter, start_iter + max_iters), total=max_iters, desc="Self-Play Train", unit="iter")
    for it in pbar:
        t0 = time.perf_counter()
        stats_before = runner.get_stats()

        completed = runner.collect_games(
            games_per_iter,
            show_progress=True,
            progress_desc=f"Iter {it + 1} Self-Play",
        )
        stats_after = runner.get_stats()
        new_games = stats_after["total_games_finished"] - stats_before["total_games_finished"]
        new_evals = stats_after["total_nn_evals"] - stats_before["total_nn_evals"]
        new_samples = int(completed["count"])
        state["total_games"] += new_games
        replay_buffer.add_completed_batch(completed, total_games=state["total_games"])
        t_sp = time.perf_counter() - t0
        nps = new_evals / max(1e-6, t_sp)

        # Training micro-steps with background pinned-memory batch prefetching
        t_tr0 = time.perf_counter()
        metrics_accum: dict[str, float] = {}
        steps_run = 0
        if optimizer is not None and len(replay_buffer) >= min_buffer_samples:
            adapter.train_mode()
            eff_bs = min(batch_size, len(replay_buffer))
            use_pin = device.type == "cuda"
            with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                next_fut = prefetch_pool.submit(replay_buffer.sample_batch, eff_bs, use_pin)
                train_pbar = tqdm(
                    range(updates_per_iter),
                    desc=f"Iter {it + 1} Train",
                    unit="step",
                    leave=False,
                )
                for step_i in train_pbar:
                    batch = next_fut.result()
                    if step_i + 1 < updates_per_iter:
                        next_fut = prefetch_pool.submit(replay_buffer.sample_batch, eff_bs, use_pin)

                    cur_lr = lr_for_step(state["global_step"], base_lr, min_lr, warmup_steps, total_lr_steps)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr

                    optimizer.zero_grad(set_to_none=True)
                    ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
                    with ctx:
                        loss, metrics = adapter.compute_loss(batch)

                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(params, grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, grad_clip)
                        optimizer.step()

                    for mk, mv in metrics.items():
                        metrics_accum[mk] = metrics_accum.get(mk, 0.0) + mv
                    state["global_step"] += 1
                    steps_run += 1
                    train_pbar.set_postfix(
                        loss=f"{metrics.get('total_loss', 0.0):.4f}",
                        lr=f"{cur_lr:.2e}",
                    )
        t_tr = time.perf_counter() - t_tr0

        state["iteration"] = it + 1
        avg_metrics = {k: v / max(1, steps_run) for k, v in metrics_accum.items()}

        postfix: dict[str, Any] = {
            "games": state["total_games"],
            "buf": len(replay_buffer),
            "nps": f"{nps:.0f}",
        }
        if steps_run > 0:
            postfix["loss"] = f"{avg_metrics.get('total_loss', 0.0):.4f}"
            postfix["pol"] = f"{avg_metrics.get('policy_loss', 0.0):.4f}"
            postfix["val"] = f"{avg_metrics.get('value_loss', 0.0):.4f}"
        else:
            postfix["status"] = "warmup"

        saved_flag = ""
        if (state["iteration"] % ckpt_every == 0) or (it + 1 == start_iter + max_iters):
            save_training_checkpoint(ckpt_dir, adapter, optimizer, scaler, replay_buffer, state)
            postfix["ckpt"] = "saved"
            saved_flag = " | ckpt=saved"

        pbar.set_postfix(postfix)
        if steps_run > 0:
            tqdm.write(
                f"[iter {state['iteration']}/{start_iter + max_iters}] "
                f"games=+{new_games} (total={state['total_games']}) | "
                f"samples=+{new_samples} (buf={len(replay_buffer)}) | "
                f"nps={nps:,.0f} | sp={t_sp:.1f}s train={t_tr:.1f}s | "
                f"loss={avg_metrics.get('total_loss', 0.0):.4f} "
                f"(pol={avg_metrics.get('policy_loss', 0.0):.4f}, "
                f"val={avg_metrics.get('value_loss', 0.0):.4f}){saved_flag}"
            )
        else:
            tqdm.write(
                f"[iter {state['iteration']}/{start_iter + max_iters}] "
                f"games=+{new_games} (total={state['total_games']}) | "
                f"samples=+{new_samples} (buf={len(replay_buffer)}/{min_buffer_samples} warmup) | "
                f"nps={nps:,.0f} | sp={t_sp:.1f}s{saved_flag}"
            )


if __name__ == "__main__":
    main()
