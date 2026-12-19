"""Train the supervised chess model on a preprocessed dataset split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import islice
from pathlib import Path
import sys
import time

import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chessnet.data.dataloader import ChessDataLoader
from chessnet.data.dataset import ChessDataset
from chessnet.data.storage import load_meta
from chessnet.models import ChessNet, WDLPOutput
from chessnet.training import supervised_losses


def _write_training_history(
    out_dir: Path,
    history: list[dict],
    train_loss_history: list[dict] | None = None,
) -> None:
    """Export validation/epoch history and optional dense train-loss curve inside `out_dir`."""
    (out_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    rows = []
    for entry in history:
        row = {key: value for key, value in entry.items() if key not in ("train", "validation")}
        for split in ("train", "validation"):
            row.update({f"{split}_{key}": value for key, value in entry[split].items()})
        rows.append(row)

    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    if train_loss_history:
        (out_dir / "train_loss.json").write_text(json.dumps(train_loss_history, indent=2), encoding="utf-8")
        with (out_dir / "train_loss.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(train_loss_history[0].keys()))
            writer.writeheader()
            writer.writerows(train_loss_history)

    figure = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    use_step = bool(train_loss_history) or (
        len(rows) > 0 and "step" in rows[0] and int(rows[0].get("validate_per_epoch", 1)) > 1
    )

    if train_loss_history:
        tx = [p["step"] for p in train_loss_history]
        ty = [p["loss"] for p in train_loss_history]
        ax.plot(tx, ty, linewidth=1.6, marker=".", markersize=4, label="Train")
        boundary_rows = train_loss_history
    else:
        xs = [row["step"] for row in rows] if use_step else [row["epoch"] for row in rows]
        ax.plot(xs, [row["train_loss"] for row in rows], marker="o", label="Train")
        boundary_rows = rows

    vx = [row["step"] for row in rows] if use_step else [row["epoch"] for row in rows]
    ax.plot(vx, [row["validation_loss"] for row in rows], marker="o", label="Val Loss")

    # Twin Y-axis for Policy Accuracy (%) on the same figure
    ax2 = ax.twinx()
    has_top1 = all("validation_policy_accuracy" in r for r in rows)
    has_top5 = all("validation_policy_top5" in r for r in rows)
    if has_top1:
        ax2.plot(
            vx,
            [r["validation_policy_accuracy"] * 100.0 for r in rows],
            color="tab:green",
            linestyle="--",
            marker="s",
            markersize=4,
            label="Val Policy Top-1 (%)",
        )
    if has_top5:
        ax2.plot(
            vx,
            [r["validation_policy_top5"] * 100.0 for r in rows],
            color="tab:red",
            linestyle=":",
            marker="^",
            markersize=4,
            label="Val Policy Top-5 (%)",
        )
    ax2.set_ylabel("Policy Accuracy (%)")
    ax2.set_ylim(0, 100)

    if use_step:
        # Mark epoch boundaries with dashed vertical lines and E<n> labels
        x_trans = ax.get_xaxis_transform()
        prev_epoch = None
        for row in boundary_rows:
            ep = row["epoch"]
            if prev_epoch is None or ep != prev_epoch:
                bx = row["step"]
                if prev_epoch is not None:
                    ax.axvline(bx, color="gray", linestyle="--", linewidth=1.0, alpha=0.6)
                ax.text(
                    bx,
                    0.97,
                    f" E{ep}",
                    transform=x_trans,
                    va="top",
                    ha="left",
                    fontsize=8,
                    color="dimgray",
                )
                prev_epoch = ep
        ax.set(xlabel="Batch step", ylabel="Total loss")
    else:
        ax.set(xlabel="Epoch", ylabel="Total loss")
        ax.set_xticks(vx if len(vx) <= 15 else vx[::max(1, len(vx) // 10)])
        ax.set_xticklabels(
            [f"E{e}" for e in (vx if len(vx) <= 15 else vx[::max(1, len(vx) // 10)])]
        )

    ax.grid(alpha=0.25)
    # Combined legend from both Y-axes
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best")
    figure.savefig(out_dir / "loss.png", dpi=150)


def _run_epoch(
    model: torch.nn.Module,
    model_head: str,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    max_batches: int | None,
    description: str,
    weights,
    grad_clip: float = 5.0,
    amp_dtype: torch.dtype | None = None,
    scaler=None,
    loss_per_epoch: int | None = None,
    global_step: int = 0,
    epoch_num: int = 1,
    train_loss_history: list[dict] | None = None,
    on_batch_end=None,
) -> tuple[dict[str, float], int, int]:
    training = optimizer is not None
    model.train(training)
    batches = loader if max_batches is None else islice(loader, max_batches)
    total_batches = (
        len(loader) if max_batches is None else min(len(loader), max_batches)
    )
    loss_interval = (
        max(1, total_batches // loss_per_epoch)
        if (training and loss_per_epoch is not None and total_batches > 0)
        else None
    )
    progress = tqdm(batches, total=total_batches, desc=description, unit="batch")
    metric_names = (
        "loss",
        "policy_loss",
        "value_loss",
        "value_mse",
        "plies_loss",
    )
    # Accumulate on GPU to avoid 9+ CPU-GPU sync stalls per batch
    totals = {name: torch.zeros((), device=device, dtype=torch.float64) for name in metric_names}
    window_totals = {name: torch.zeros((), device=device, dtype=torch.float64) for name in metric_names}
    window_examples = 0
    window_start = time.perf_counter()
    examples = 0
    policy_correct = torch.zeros((), device=device, dtype=torch.int64)
    wdl_correct = torch.zeros((), device=device, dtype=torch.int64)
    top5 = torch.zeros((), device=device, dtype=torch.int64)
    ply_mae = torch.zeros((), device=device, dtype=torch.float64)

    use_autocast = amp_dtype is not None and device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for batch_idx, batch in enumerate(progress, start=1):
        batch = {
            name: (tensor if tensor.device == device else tensor.to(device, non_blocking=device.type == "cuda"))
            for name, tensor in batch.items()
        }
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                policy_logits, value_output = model(batch["planes"])
                metrics = supervised_losses(policy_logits, value_output, batch, policy_weight=weights[0], value_weight=weights[1], plies_weight=weights[2])
            if optimizer is not None:
                if scaler is not None:
                    scaler.scale(metrics["loss"]).backward()
                    scaler.unscale_(optimizer)
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    metrics["loss"].backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

        batch_size = int(batch["policy"].shape[0])
        examples += batch_size
        window_examples += batch_size
        top5.add_(metrics["policy_top5_correct"])
        if isinstance(value_output, WDLPOutput):
            ply_mae.add_((value_output.plies_left.detach().float() - batch["plies_left"].float()).abs().sum() * 100.0)
        for name in metric_names:
            val = metrics[name].detach().double() * batch_size
            totals[name].add_(val)
            window_totals[name].add_(val)
        policy_correct.add_(metrics["policy_top1_correct"])
        if model_head == "wdlp":
            if not isinstance(value_output, WDLPOutput):
                raise TypeError("WDLP model returned a non-WDLP value output")
            wdl_correct.add_((value_output.wdl_logits.detach().argmax(dim=1) == batch["wdl"]).sum())

        if training:
            global_step += 1
            if loss_interval is not None and ((batch_idx % loss_interval == 0) or (batch_idx == total_batches)):
                dt = max(1e-6, time.perf_counter() - window_start)
                w_loss = float(window_totals["loss"].item()) / window_examples
                w_pol = float(window_totals["policy_loss"].item()) / window_examples
                w_val = float(window_totals["value_loss"].item()) / window_examples
                w_ply = float(window_totals["plies_loss"].item()) / window_examples
                if train_loss_history is not None:
                    train_loss_history.append(
                        dict(
                            epoch=epoch_num,
                            step=global_step,
                            loss=w_loss,
                            policy_loss=w_pol,
                            value_loss=w_val,
                            plies_loss=w_ply,
                        )
                    )
                progress.set_postfix(
                    loss=f"{w_loss:.4f}",
                    pol=f"{w_pol:.4f}",
                    val=f"{w_val:.4f}",
                    ply=f"{w_ply:.4f}",
                    pps=f"{window_examples / dt:,.0f}",
                )
                for name in metric_names:
                    window_totals[name].zero_()
                window_examples = 0
                window_start = time.perf_counter()
            elif loss_interval is None and (batch_idx % 20 == 0 or batch_idx == total_batches):
                progress.set_postfix(loss=f"{float(metrics['loss'].detach().item()):.4f}")

            if on_batch_end is not None:
                snap = {name: float(totals[name].item()) / examples for name in metric_names}
                snap["policy_top5"] = float(top5.item()) / examples
                snap["plies_mae_clipped"] = float(ply_mae.item()) / examples
                snap["policy_accuracy"] = float(policy_correct.item()) / examples
                if model_head == "wdlp":
                    snap["wdl_accuracy"] = float(wdl_correct.item()) / examples
                should_stop = on_batch_end(global_step, snap, examples)
                model.train(True)
                if should_stop:
                    break
        elif batch_idx % 20 == 0 or batch_idx == total_batches:
            progress.set_postfix(loss=f"{float(metrics['loss'].detach().item()):.4f}")
    progress.close()

    if examples == 0:
        raise ValueError(f"No batches processed for {description}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    averages = {name: float(totals[name].item()) / examples for name in metric_names}
    averages["positions_per_second"] = examples / max(1e-6, time.perf_counter() - started)
    if device.type == "cuda":
        averages["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    averages["policy_top5"] = float(top5.item()) / examples
    averages["plies_mae_clipped"] = float(ply_mae.item()) / examples
    averages["policy_accuracy"] = float(policy_correct.item()) / examples
    if model_head == "wdlp":
        averages["wdl_accuracy"] = float(wdl_correct.item()) / examples
    return averages, examples, global_step


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _load_model_config(path: Path) -> tuple[str, dict]:
    """Load model architecture config from a YAML file."""
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError(f"--config-model expects a YAML mapping: {path}")

    allowed = {"name", "description", "version", "head", "backbone", "kernel", "channels", "blocks", "expansion"}
    unknown = set(settings.keys()) - allowed
    if unknown:
        raise ValueError(f"Unsupported model config key(s) in {path}: {sorted(unknown)}")

    model_name = str(settings.get("name", path.stem))
    model_cfg = {
        "version": str(settings.get("version", "v2")),
        "head": str(settings.get("head", "wdlp")),
        "backbone": str(settings.get("backbone", "mobilenet")),
        "kernel": str(settings.get("kernel", "standard")),
        "channels": int(settings.get("channels", 96)),
        "blocks": int(settings.get("blocks", 6)),
        "expansion": int(settings.get("expansion", 6)),
    }
    return model_name, model_cfg


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train ChessNet using a model architecture YAML and CLI training parameters."
    )
    parser.add_argument(
        "--config-model",
        "--config",
        dest="config_model",
        type=Path,
        required=True,
        help="Path to model configuration YAML (e.g. config/m4.yaml)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/kingbase_10k"), help="Preprocessed dataset directory")
    parser.add_argument(
        "--dir-output",
        type=Path,
        default=None,
        help="Output directory for checkpoints, metrics, and plots (default: checkpoints/<model>_seed<seed>)",
    )
    # Training hyperparameters
    parser.add_argument("--epochs", type=_positive_int, default=10)
    parser.add_argument("--batch-size", type=_positive_int, default=256)
    parser.add_argument("--learning-rate", type=_positive_float, default=1e-3)
    parser.add_argument(
        "--regularization-rate",
        "--weight-decay",
        dest="regularization_rate",
        type=float,
        default=1e-4,
        help="L2 weight decay regularization rate for AdamW",
    )
    parser.add_argument("--policy-weight", type=float, default=0.988)
    parser.add_argument("--value-weight", type=float, default=0.01)
    parser.add_argument("--plies-weight", type=float, default=0.002)
    parser.add_argument("--grad-clip", type=float, default=5.0, help="Gradient clipping norm (0 to disable)")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (0 to disable)")
    parser.add_argument(
        "--validate-per-epoch",
        type=_positive_int,
        default=1,
        help="Number of validation runs per epoch (default: 1 at end of epoch; >1 auto-computes batch interval)",
    )
    parser.add_argument(
        "--loss-per-epoch",
        type=_positive_int,
        default=None,
        help="Number of training-loss points to record & plot per epoch (auto-computes batch interval)",
    )
    # Runtime / system options
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-batches", type=_positive_int, help="Optional cap on batches per epoch (smoke test)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision (default: fp16 + GradScaler)")
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 instead of float16 when --amp is enabled (no GradScaler)")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(model) for faster execution")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate held-out test split after training")
    parser.add_argument("--resume", type=Path, help="Resume exact training run from a checkpoint (.pt)")
    parser.add_argument(
        "--init-from",
        type=Path,
        help="Initialize model weights and append history/loss from a checkpoint (.pt) while allowing new CLI hyperparameters/data",
    )
    return parser


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def train(args: argparse.Namespace) -> None:
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")
    if args.resume is not None and args.init_from is not None:
        raise ValueError("Specify only one of --resume or --init-from, not both")
    if min(args.policy_weight, args.value_weight, args.plies_weight, args.regularization_rate, args.grad_clip) < 0:
        raise ValueError("Weights, regularization-rate, and grad-clip must be nonnegative")

    model_name, model_cfg = _load_model_config(args.config_model)
    out_dir: Path = args.dir_output or Path(f"checkpoints/{model_name}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_latest = out_dir / "latest.pt"
    ckpt_best = out_dir / "best.pt"

    torch.manual_seed(args.seed)
    device = _resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    dataset = ChessDataset(
        data_dir=args.data_dir,
        split="train",
        version=model_cfg["version"],
    )
    val_dataset = ChessDataset(
        data_dir=args.data_dir,
        split="val",
        version=model_cfg["version"],
    )
    if len(dataset) == 0:
        raise ValueError(f"Training split is empty: {args.data_dir}")
    if len(val_dataset) == 0:
        raise ValueError(f"Validation split is empty: {args.data_dir}")

    train_loader = ChessDataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        block_shuffle=True,
        num_workers=args.num_workers,
        prefetch_factor=2,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        device=device,
        non_blocking=device.type == "cuda",
        seed=args.seed,
    )
    val_loader = ChessDataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        block_shuffle=False,
        num_workers=args.num_workers,
        prefetch_factor=2,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        device=device,
        non_blocking=device.type == "cuda",
        seed=args.seed,
    )
    raw_model = ChessNet(**model_cfg).to(device)
    model_head = raw_model.head
    model: torch.nn.Module = (
        torch.compile(raw_model) if args.compile and hasattr(torch, "compile") else raw_model
    )
    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.regularization_rate,
        fused=(device.type == "cuda"),
    )

    if args.amp and device.type == "cuda":
        if args.bf16:
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("--bf16 was requested, but this CUDA device does not support bfloat16.")
            amp_dtype = torch.bfloat16
            scaler = None
        else:
            amp_dtype = torch.float16
            scaler = torch.amp.GradScaler("cuda")
    else:
        amp_dtype = None
        scaler = None

    print(
        f"Training [{model_name}] ({model_cfg['backbone']}, kernel={model_cfg['kernel']}, "
        f"version={model_cfg['version']}, C={model_cfg['channels']}, B={model_cfg['blocks']}, "
        f"head={model_cfg['head']}, amp={amp_dtype}, compile={args.compile}) | "
        f"{len(dataset):,} train / {len(val_dataset):,} val | "
        f"validate_per_epoch={args.validate_per_epoch} | "
        f"loss_per_epoch={args.loss_per_epoch} | "
        f"device={device} | out_dir={out_dir}"
    )
    weights = (args.policy_weight, args.value_weight, args.plies_weight)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    metadata = json.dumps(load_meta(args.data_dir), sort_keys=True).encode()
    run_config = dict(
        policy_objective="legal_masked_ce_v1",
        dataset_metadata_sha256=hashlib.sha256(metadata).hexdigest(),
        model_name=model_name,
        config_model=str(args.config_model.resolve()),
        seed=args.seed,
        weights=weights,
        data_dir=str(args.data_dir.resolve()),
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        regularization_rate=args.regularization_rate,
        grad_clip=args.grad_clip,
        amp=args.amp,
        bf16=args.bf16,
        compile=args.compile,
        validate_per_epoch=args.validate_per_epoch,
        loss_per_epoch=args.loss_per_epoch,
        max_batches=args.max_batches,
    )
    (out_dir / "model_config.yaml").write_text(
        yaml.safe_dump({"name": model_name, **model_cfg}, sort_keys=False),
        encoding="utf-8",
    )

    history = []
    train_loss_history: list[dict] = []
    best = float("inf")
    stale = 0
    start = 1
    global_step = 0
    best_path = ckpt_best
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state["model_config"] != model_cfg or state["training_config"] != run_config:
            raise ValueError("Resume configuration mismatch")
        raw_model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        history, best, stale = state["history"], state["best"], state["stale"]
        train_loss_history = list(state.get("train_loss_history", []))
        start = state["epoch"] + 1
        global_step = int(state.get("global_step", 0))
        best_path = Path(state["best_path"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    elif args.init_from:
        state = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if state.get("model_config") != model_cfg:
            raise ValueError(
                f"--init-from architecture mismatch: checkpoint={state.get('model_config')} vs current={model_cfg}"
            )
        raw_model.load_state_dict(state["model_state_dict"])
        history = list(state.get("history", []))
        train_loss_history = list(state.get("train_loss_history", []))
        best = float(state.get("best", float("inf")))
        stale = 0
        start = int(state.get("epoch", 0)) + 1
        global_step = int(state.get("global_step", 0))
        if start > args.epochs:
            raise ValueError(
                f"Checkpoint is already at epoch {start - 1}; pass --epochs >= {start} to continue training."
            )
        # Seed best.pt with the initialized checkpoint in case new epochs don't beat `best`
        if not best_path.exists():
            torch.save(state, best_path)
        print(
            f"[init-from] Loaded weights & history from {args.init_from} "
            f"(continuing from epoch={start}, step={global_step}, prev_entries={len(history)}, best_val={best:.4f})"
        )

    def _run_validation_and_checkpoint(epoch: int, step: int, tr: dict[str, float], n_train: int) -> bool:
        nonlocal best, stale
        desc = f"Val e{epoch} s{step}" if args.validate_per_epoch > 1 else f"Val {epoch}"
        va, nv, _ = _run_epoch(
            model, model_head, val_loader, device, None, args.max_batches,
            desc, weights, grad_clip=args.grad_clip, amp_dtype=amp_dtype, scaler=scaler,
        )
        scheduler.step(va["loss"])
        history.append(dict(
            epoch=epoch,
            step=step,
            validate_per_epoch=args.validate_per_epoch,
            train_examples=n_train,
            validation_examples=nv,
            train=tr,
            validation=va,
            lr=optimizer.param_groups[0]["lr"],
        ))
        improved = va["loss"] < best
        if improved:
            best, stale = va["loss"], 0
        else:
            stale += 1
        ckpt_state = dict(
            model_state_dict=raw_model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            model_config=model_cfg,
            training_config=run_config,
            history=history,
            train_loss_history=train_loss_history,
            epoch=epoch,
            global_step=step,
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict() if scaler else None,
            best=best,
            stale=stale,
            best_path=str(best_path.resolve()),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        )
        if improved:
            torch.save(ckpt_state, best_path)
        torch.save(ckpt_state, ckpt_latest)
        _write_training_history(out_dir, history, train_loss_history=train_loss_history)
        tqdm.write(
            f"[Epoch {epoch} | Step {step}] train loss={tr['loss']:.4f}, "
            f"val loss={va['loss']:.4f}, val mse={va['value_mse']:.4f}, "
            f"top1={va['policy_accuracy'] * 100:.2f}%, top5={va['policy_top5'] * 100:.2f}%, "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
        return args.patience > 0 and stale >= args.patience

    stop_training = False
    for epoch in range(start, args.epochs + 1):
        train_loader.set_epoch(epoch)
        total_epoch_batches = (
            len(train_loader) if args.max_batches is None else min(len(train_loader), args.max_batches)
        )
        val_interval = (
            max(1, total_epoch_batches // args.validate_per_epoch)
            if (args.validate_per_epoch > 1 and total_epoch_batches > 0)
            else None
        )
        epoch_batch_idx = 0
        validated_end = False

        def _on_batch_end(step: int, tr_snap: dict[str, float], n_seen: int) -> bool:
            nonlocal epoch_batch_idx, validated_end
            epoch_batch_idx += 1
            if val_interval is not None and (
                (epoch_batch_idx % val_interval == 0) or (epoch_batch_idx == total_epoch_batches)
            ):
                if epoch_batch_idx == total_epoch_batches:
                    validated_end = True
                return _run_validation_and_checkpoint(epoch, step, tr_snap, n_seen)
            return False

        tr, n, global_step = _run_epoch(
            model, model_head, train_loader, device, optimizer, args.max_batches,
            f"Epoch {epoch}", weights, grad_clip=args.grad_clip, amp_dtype=amp_dtype, scaler=scaler,
            loss_per_epoch=args.loss_per_epoch, global_step=global_step,
            epoch_num=epoch, train_loss_history=train_loss_history,
            on_batch_end=_on_batch_end if val_interval is not None else None,
        )

        if val_interval is None:
            stop_training = _run_validation_and_checkpoint(epoch, global_step, tr, n)
        elif not validated_end and args.patience > 0 and stale >= args.patience:
            stop_training = True
        elif args.patience > 0 and stale >= args.patience:
            stop_training = True

        if stop_training:
            break

    if not best_path.exists():
        raise RuntimeError("Best checkpoint missing")
    raw_model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model_state_dict"])
    if not args.evaluate_test:
        return
    test = ChessDataset(args.data_dir, split="test", version=model_cfg["version"])
    if len(test):
        loader = ChessDataLoader(
            test,
            batch_size=args.batch_size,
            shuffle=False,
            block_shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            device=device,
            non_blocking=device.type == "cuda",
        )
        metrics, count, _ = _run_epoch(
            model, model_head, loader, device, None, args.max_batches,
            "Test", weights, grad_clip=args.grad_clip, amp_dtype=amp_dtype, scaler=scaler,
        )
        (out_dir / "test.json").write_text(
            json.dumps(dict(metrics=metrics, examples=count, smoke_test=args.max_batches is not None), indent=2),
            encoding="utf-8",
        )


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
