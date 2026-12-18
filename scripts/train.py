"""Train the supervised chess model on a preprocessed dataset split."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from itertools import islice
import math
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chessnet.data.dataset import ChessDataset
from chessnet.models import ChessNet, WDLPOutput
from chessnet.training import supervised_losses


def _run_epoch(
    model: ChessNet,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    use_fp16: bool,
    loss_weights: dict[str, float],
    max_batches: int | None,
    description: str,
) -> tuple[dict[str, float], int]:
    training = optimizer is not None
    model.train(training)
    batches = loader if max_batches is None else islice(loader, max_batches)
    total_batches = (
        len(loader) if max_batches is None else min(len(loader), max_batches)
    )
    progress = tqdm(batches, total=total_batches, desc=description, unit="batch")
    metric_names = (
        "loss",
        "policy_loss",
        "mse_loss",
        "wdl_loss",
        "plies_loss",
    )
    totals = dict.fromkeys(metric_names, 0.0)
    examples = 0
    policy_correct = 0
    wdl_correct = 0

    for batch in progress:
        batch = {
            name: tensor.to(device, non_blocking=device.type == "cuda")
            for name, tensor in batch.items()
        }
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_fp16
            else nullcontext()
        )
        with torch.set_grad_enabled(training), autocast_context:
            policy_logits, value_output = model(batch["planes"])
            metrics = supervised_losses(
                policy_logits,
                value_output,
                batch,
                policy_weight=loss_weights["policy_weight"],
                mse_weight=loss_weights["mse_weight"],
                wdl_weight=loss_weights["wdl_weight"],
                plies_weight=loss_weights["plies_weight"],
            )
        if optimizer is not None:
            if scaler is None:
                metrics["loss"].backward()
                optimizer.step()
            else:
                scaler.scale(metrics["loss"]).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = int(batch["policy"].shape[0])
        examples += batch_size
        for name in metric_names:
            totals[name] += float(metrics[name].detach()) * batch_size
        policy_correct += int(
            (policy_logits.argmax(dim=1) == batch["policy"]).sum().item()
        )
        if model.head == "wdlp":
            if not isinstance(value_output, WDLPOutput):
                raise TypeError("WDLP model returned a non-WDLP value output")
            wdl_correct += int(
                (value_output.wdl_logits.argmax(dim=1) == batch["wdl"])
                .sum()
                .item()
            )
        progress.set_postfix(loss=f"{float(metrics['loss'].detach()):.4f}")
    progress.close()

    if examples == 0:
        raise ValueError(f"No batches processed for {description}")
    averages = {name: total / examples for name, total in totals.items()}
    averages["policy_accuracy"] = policy_correct / examples
    if model.head == "wdlp":
        averages["wdl_accuracy"] = wdl_correct / examples
    return averages, examples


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


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train ChessNet on the train split of a preprocessed dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/kingbase_1k"))
    parser.add_argument("--version", choices=("v1", "v2"), default="v2")
    parser.add_argument("--head", choices=("mse", "wdlp"), default="wdlp")
    parser.add_argument("--epochs", type=_positive_int, default=1)
    parser.add_argument("--batch-size", type=_positive_int, default=32)
    parser.add_argument("--channels", type=_positive_int, default=16)
    parser.add_argument("--blocks", type=_positive_int, default=2)
    parser.add_argument("--learning-rate", type=_positive_float, default=1e-3)
    parser.add_argument("--policy-weight", type=_nonnegative_float, default=0.98)
    parser.add_argument("--mse-weight", type=_nonnegative_float, default=0.02)
    parser.add_argument("--wdl-weight", type=_nonnegative_float, default=0.01)
    parser.add_argument("--plies-weight", type=_nonnegative_float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=_positive_int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--precision",
        choices=("auto", "fp32", "fp16"),
        default="auto",
        help="auto uses FP16 autocast on CUDA and FP32 otherwise",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/kingbase_1k_v2_wdlp.pt"),
    )
    return parser


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def _use_fp16(requested: str, device: torch.device) -> bool:
    if requested == "fp32":
        return False
    if device.type != "cuda":
        if requested == "fp16":
            raise RuntimeError("FP16 training requires CUDA; use --precision auto on CPU")
        return False
    return True


def train(args: argparse.Namespace) -> None:
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")

    torch.manual_seed(args.seed)
    device = _resolve_device(args.device)
    use_fp16 = _use_fp16(args.precision, device)
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None
    loss_weights = {
        "policy_weight": args.policy_weight,
        "mse_weight": args.mse_weight,
        "wdl_weight": args.wdl_weight,
        "plies_weight": args.plies_weight,
    }
    if not any(weight > 0 for weight in loss_weights.values()):
        raise ValueError("At least one loss weight must be positive")
    dataset = ChessDataset(
        data_dir=args.data_dir,
        split="train",
        version=args.version,
    )
    val_dataset = ChessDataset(
        data_dir=args.data_dir,
        split="val",
        version=args.version,
    )
    if len(dataset) == 0:
        raise ValueError(f"Training split is empty: {args.data_dir}")
    if len(val_dataset) == 0:
        raise ValueError(f"Validation split is empty: {args.data_dir}")

    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = ChessNet(
        version=args.version,
        head=args.head,
        channels=args.channels,
        blocks=args.blocks,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(
        f"Training {len(dataset):,} positions and validating on "
        f"{len(val_dataset):,} from {args.data_dir} "
        f"on {device} ({args.version}, {args.head}, "
        f"{'float16 AMP' if use_fp16 else 'float32'})"
    )
    examples_seen = 0
    history: list[dict[str, object]] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics, train_examples = _run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            scaler,
            use_fp16,
            loss_weights,
            args.max_batches,
            f"Train {epoch}/{args.epochs}",
        )
        val_metrics, val_examples = _run_epoch(
            model,
            val_loader,
            device,
            optimizer=None,
            scaler=scaler,
            use_fp16=use_fp16,
            loss_weights=loss_weights,
            max_batches=args.max_batches,
            description=f"Val {epoch}/{args.epochs}",
        )
        examples_seen += train_examples
        history.append(
            {
                "epoch": epoch,
                "train_examples": train_examples,
                "validation_examples": val_examples,
                "train": train_metrics,
                "validation": val_metrics,
            }
        )
        print(
            f"Epoch {epoch}: train loss={train_metrics['loss']:.4f}, "
            f"policy top-1={train_metrics['policy_accuracy']:.3f}; "
            f"val loss={val_metrics['loss']:.4f}, "
            f"policy top-1={val_metrics['policy_accuracy']:.3f}"
        )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    training_config = {
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "examples_seen": examples_seen,
        "seed": args.seed,
        "device": str(device),
        "precision": "float16_amp" if use_fp16 else "float32",
        "loss_weights": loss_weights,
    }
    model_config = {
        "version": args.version,
        "head": args.head,
        "channels": args.channels,
        "blocks": args.blocks,
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "training_config": training_config,
            "history": history,
        },
        args.checkpoint,
    )
    metrics_path = args.checkpoint.with_suffix(".metrics.json")
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(
            {
                "model_config": model_config,
                "training_config": training_config,
                "history": history,
            },
            metrics_file,
            indent=2,
        )
    print(f"Checkpoint saved to {args.checkpoint}")
    print(f"Training metrics saved to {metrics_path}")


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
