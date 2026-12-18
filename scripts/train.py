"""Train the supervised chess model on a preprocessed dataset split."""

from __future__ import annotations

import argparse
import json
from itertools import islice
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
    max_batches: int | None,
    description: str,
    weights=(1.0, 0.01, 0.01),
    scaler=None,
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
        "value_loss",
        "value_mse",
        "plies_loss",
    )
    totals = dict.fromkeys(metric_names, 0.0)
    examples = 0
    policy_correct = 0
    wdl_correct = 0
    top5 = 0
    ply_mae = 0.0

    for batch in progress:
        batch = {
            name: tensor.to(device, non_blocking=device.type == "cuda")
            for name, tensor in batch.items()
        }
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                policy_logits, value_output = model(batch["planes"])
                metrics = supervised_losses(policy_logits, value_output, batch, policy_weight=weights[0], value_weight=weights[1], plies_weight=weights[2])
            if optimizer is not None:
                if scaler is not None:
                    scaler.scale(metrics["loss"]).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    metrics["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()

        batch_size = int(batch["policy"].shape[0])
        examples += batch_size
        top5 += int((policy_logits.topk(5, dim=1).indices == batch["policy"][:,None]).any(dim=1).sum())
        if isinstance(value_output, WDLPOutput):
            ply_mae += float((value_output.plies_left.detach().float()-batch["plies_left"].float()).abs().sum())*100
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
    averages["policy_top5"] = top5 / examples
    averages["plies_mae_clipped"] = ply_mae / examples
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


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train ChessNet on the train split of a preprocessed dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/kingbase_1k"))
    parser.add_argument("--model", choices=("m1","m2","m3","m4"), default="m1")
    parser.add_argument("--head", choices=("wdlp",), default="wdlp")
    parser.add_argument("--epochs", type=_positive_int, default=1)
    parser.add_argument("--batch-size", type=_positive_int, default=32)
    parser.add_argument("--channels", type=_positive_int, default=96)
    parser.add_argument("--blocks", type=_positive_int, default=6)
    parser.add_argument("--learning-rate", type=_positive_float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=_positive_int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
    )
    parser.add_argument("--value-weight", type=float, default=0.01)
    parser.add_argument("--plies-weight", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate held-out test only after tuning")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--patience", type=int, default=5)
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

    args.version, kernel = {"m1":("lc0","standard"),"m2":("v2","standard"),"m3":("lc0","krb"),"m4":("v2","krb")}[args.model]
    if args.channels != 96 or args.blocks != 6:
        raise ValueError("Experiment requires 6 blocks and 96 channels")
    torch.manual_seed(args.seed)
    device = _resolve_device(args.device)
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
        generator=torch.Generator().manual_seed(args.seed),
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
        backbone="mobilenet", kernel=kernel, expansion=6,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    print(
        f"Training {len(dataset):,} positions and validating on "
        f"{len(val_dataset):,} from {args.data_dir} "
        f"on {device} ({args.version}, {args.head})"
    )
    if min(args.value_weight, args.plies_weight, args.weight_decay) < 0:
        raise ValueError("Weights must be nonnegative")
    weights = (1.0, args.value_weight, args.plies_weight)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None
    config = dict(version=args.version, head=args.head, channels=96, blocks=6,
                  backbone="mobilenet", kernel=kernel, expansion=6)
    run_config = dict(model=args.model, seed=args.seed, weights=weights,
                      data_dir=str(args.data_dir.resolve()), batch_size=args.batch_size,
                      learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                      amp=args.amp, max_batches=args.max_batches)
    history = []
    best = float("inf")
    stale = 0
    start = 1
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_path = args.checkpoint.with_suffix(".best.pt")
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state["model_config"] != config or state["training_config"] != run_config:
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        history, best, stale = state["history"], state["best"], state["stale"]
        start = state["epoch"] + 1
        best_path = Path(state["best_path"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    for epoch in range(start, args.epochs + 1):
        train_loader.generator.manual_seed(args.seed + epoch)
        tr, n = _run_epoch(model, train_loader, device, optimizer, args.max_batches, f"Train {epoch}", weights, scaler)
        va, nv = _run_epoch(model, val_loader, device, None, args.max_batches, f"Val {epoch}", weights, scaler)
        scheduler.step(va["loss"])
        history.append(dict(epoch=epoch, train_examples=n, validation_examples=nv,
                            train=tr, validation=va, lr=optimizer.param_groups[0]["lr"]))
        improved = va["loss"] < best
        if improved:
            best, stale = va["loss"], 0
        else:
            stale += 1
        state = dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                     model_config=config, training_config=run_config, history=history, epoch=epoch,
                     scheduler=scheduler.state_dict(), scaler=scaler.state_dict() if scaler else None,
                     best=best, stale=stale, best_path=str(best_path.resolve()), rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else None)
        if improved:
            torch.save(state, best_path)
        torch.save(state, args.checkpoint)
        args.checkpoint.with_suffix(".metrics.json").write_text(json.dumps(history, indent=2))
        print(f"Epoch {epoch}: validation loss={va['loss']:.4f}, top1={va['policy_accuracy']:.4f}")
        if args.patience > 0 and stale >= args.patience:
            break
    if not best_path.exists():
        raise RuntimeError("Best checkpoint missing")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model_state_dict"])
    if not args.evaluate_test:
        return
    test = ChessDataset(args.data_dir, split="test", version=args.version)
    if len(test):
        loader = DataLoader(test, batch_size=args.batch_size, num_workers=args.num_workers)
        metrics, count = _run_epoch(model, loader, device, None, args.max_batches, "Test", weights, scaler)
        args.checkpoint.with_suffix(".test.json").write_text(json.dumps(dict(metrics=metrics, examples=count, smoke_test=args.max_batches is not None), indent=2))


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = Path(f"checkpoints/{args.model}_seed{args.seed}.pt")
    train(args)


if __name__ == "__main__":
    main()
