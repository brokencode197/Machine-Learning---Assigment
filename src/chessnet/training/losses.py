from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F

from chessnet.models.network import WDLPOutput, scalar_value


def supervised_losses(
    policy_logits: torch.Tensor,
    value_output: torch.Tensor | WDLPOutput,
    batch: Mapping[str, torch.Tensor],
    *,
    policy_weight: float = 1.0,
    value_weight: float = 1.0,
    plies_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute losses for batches returned by `ChessDataset`.

    WDL classes follow the dataset order: loss=0, draw=1, win=2. Batches from the supervised
    dataset supply a legal mask. Legacy callers can supply unmasked batches.
    """
    logits = policy_logits.float()
    if "legal_mask" in batch:
        logits = logits.masked_fill(~batch["legal_mask"], -torch.inf)
    policy_loss = F.cross_entropy(logits, batch["policy"])
    with torch.no_grad():
        target = batch["policy"]
        top1 = (logits.argmax(dim=1) == target).sum()
        top5 = (logits.topk(min(5, logits.size(1)), dim=1).indices == target[:, None]).any(dim=1).sum()
    value_mse = F.mse_loss(scalar_value(value_output), batch["value"].float())
    plies_loss = policy_loss.new_zeros(())

    if isinstance(value_output, WDLPOutput):
        value_loss = F.cross_entropy(
            value_output.wdl_logits.float(),
            batch["wdl"],
        )
        plies_loss = F.mse_loss(
            value_output.plies_left.float(),
            batch["plies_left"].float(),
        )
    else:
        value_loss = value_mse

    total = (
        policy_weight * policy_loss
        + value_weight * value_loss
        + plies_weight * plies_loss
    )
    return {
        "loss": total,
        "policy_top1_correct": top1,
        "policy_top5_correct": top5,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "value_mse": value_mse,
        "plies_loss": plies_loss,
    }
