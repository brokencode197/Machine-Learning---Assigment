
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from chessnet.encoding.planes import VersionType, get_num_planes
from chessnet.encoding.policy_map import POLICY_SIZE
from chessnet.models.blocks import ResidualBlock, MobileBlock


ValueHead = Literal["mse", "wdlp"]


@dataclass
class WDLPOutput:
    """WDL logits ordered as loss, draw, win,
    plus normalized plies remaining.
    """

    wdl_logits: torch.Tensor
    plies_left: torch.Tensor


class ChessNet(nn.Module):
    """Chess policy/value network with ResNet or MobileNet backbone."""

    def __init__(
        self,
        version: VersionType = "v2",
        head: ValueHead = "mse",
        channels: int = 128,
        blocks: int = 6,
        backbone: str = "resnet",
        kernel: str = "standard",
        expansion: int = 6,
    ) -> None:
        super().__init__()

        if head not in ("mse", "wdlp"):
            raise ValueError(f"Unknown value head: {head!r}")

        if channels < 1 or blocks < 1 or expansion < 1:
            raise ValueError(
                "channels, blocks and expansion must be positive"
            )

        if backbone not in ("resnet", "mobilenet"):
            raise ValueError(f"Unknown backbone: {backbone!r}")

        if kernel not in ("standard", "krb"):
            raise ValueError(f"Unknown kernel: {kernel!r}")

        if backbone == "resnet" and kernel != "standard":
            raise ValueError(
                "ResNet only supports the standard kernel"
            )

        self.version = version
        self.head = head
        self.input_channels = get_num_planes(version)

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(
                self.input_channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

        # Backbone
        self.trunk = nn.Sequential(
            *(
                ResidualBlock(channels)
                if backbone == "resnet"
                else MobileBlock(channels, kernel, expansion)
                for _ in range(blocks)
            )
        )

        # Policy head
        self.policy = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, 73, kernel_size=1),
        )

        # Value head
        # MSE: scalar value
        # WDLP: loss, draw, win logits
        self.value = nn.Sequential(
            nn.Conv2d(
                channels,
                8,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 1 if head == "mse" else 3),
        )

        # Independent plies head (WDLP only)
        self.plies = (
            nn.Sequential(
                nn.Conv2d(
                    channels,
                    8,
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm2d(8),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(8 * 8 * 8, 128),
                nn.ReLU(),
                nn.Linear(128, 1),
                nn.Softplus(),
            )
            if head == "wdlp"
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | WDLPOutput]:

        if x.ndim != 4 or x.shape[1:] != (
            self.input_channels,
            8,
            8,
        ):
            raise ValueError(
                f"Expected input shape "
                f"(batch, {self.input_channels}, 8, 8), "
                f"got {tuple(x.shape)}"
            )

        x = x.to(dtype=next(self.parameters()).dtype)

        # Shared feature extraction
        features = self.trunk(self.stem(x))

        # Policy prediction
        # (B, 73, 8, 8) -> (B, 8, 8, 73) -> (B, 4672)
        policy_logits = (
            self.policy(features)
            .permute(0, 2, 3, 1)
            .reshape(x.shape[0], POLICY_SIZE)
        )

        # Value prediction
        value_output = self.value(features)

        # Scalar value head
        if self.head == "mse":
            return (
                policy_logits,
                value_output.squeeze(1).tanh(),
            )

        # WDLP head
        if self.plies is None:
            raise RuntimeError(
                "WDLP head is missing its plies head"
            )

        plies_output = self.plies(features).squeeze(1)

        return policy_logits, WDLPOutput(
            wdl_logits=value_output,
            plies_left=plies_output,
        )


def scalar_value(
    output: torch.Tensor | WDLPOutput,
) -> torch.Tensor:
    """Return expected value from the side-to-move
    perspective, in [-1, 1].
    """

    if isinstance(output, WDLPOutput):
        probs = output.wdl_logits.float().softmax(dim=-1)
        return probs[:, 2] - probs[:, 0]

    return output.float()


def build_model(
    version: VersionType = "v2",
    head: ValueHead = "mse",
    channels: int = 128,
    blocks: int = 6,
    backbone: str = "resnet",
    kernel: str = "standard",
    expansion: int = 6,
) -> ChessNet:

    return ChessNet(
        version=version,
        head=head,
        channels=channels,
        blocks=blocks,
        backbone=backbone,
        kernel=kernel,
        expansion=expansion,
    )
