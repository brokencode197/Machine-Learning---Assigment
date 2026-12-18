from __future__ import annotations

from collections.abc import Mapping
import math

import torch
import torch.nn.functional as F

from chessnet.models.network import WDLPOutput, scalar_value


def supervised_losses(
    policy_logits: torch.Tensor,
    value_output: torch.Tensor | WDLPOutput,
    batch: Mapping[str, torch.Tensor],
    *,
    policy_weight: float = 0.98,
    mse_weight: float = 0.02,
    wdl_weight: float = 0.01,
    plies_weight: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Compute losses for batches returned by `ChessDataset`.

    WDL classes follow the dataset order: loss=0, draw=1, win=2. Legal-move
    masking is applied at inference time; the compact dataset has no legal mask.
    """
    weights = (policy_weight, mse_weight, wdl_weight, plies_weight)
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Loss weights must be finite and non-negative")
    if not any(weight > 0 for weight in weights):
        raise ValueError("At least one loss weight must be positive")

    policy_loss = F.cross_entropy(policy_logits.float(), batch["policy"])
    mse_loss = F.mse_loss(scalar_value(value_output), batch["value"].float())
    wdl_loss = policy_loss.new_zeros(())
    plies_loss = policy_loss.new_zeros(())

    if isinstance(value_output, WDLPOutput):
        wdl_loss = F.cross_entropy(
            value_output.wdl_logits.float(),
            batch["wdl"],
        )
        plies_loss = F.mse_loss(
            value_output.plies_left.float(),
            batch["plies_left"].float(),
        )

    total = (
        policy_weight * policy_loss
        + mse_weight * mse_loss
        + wdl_weight * wdl_loss
        + plies_weight * plies_loss
    )
    return {
        "loss": total,
        "policy_loss": policy_loss,
        "mse_loss": mse_loss,
        "wdl_loss": wdl_loss,
        "plies_loss": plies_loss,
        "value_loss": wdl_loss if isinstance(value_output, WDLPOutput) else mse_loss,
        "value_mse": mse_loss,
    }
