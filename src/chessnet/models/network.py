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
    """WDL logits ordered as loss, draw, win, plus normalized plies remaining."""

    wdl_logits: torch.Tensor
    plies_left: torch.Tensor


class ChessNet(nn.Module):
    """ResNet policy/value model for the project's 38- or 51-plane inputs."""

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
        if channels < 1 or blocks < 1:
            raise ValueError("channels and blocks must be positive")

        if backbone not in ("resnet","mobilenet") or kernel not in ("standard","krb") or (backbone=="resnet" and kernel!="standard"):
            raise ValueError("Invalid backbone/kernel combination")
        self.version = version
        self.head = head
        self.input_channels = get_num_planes(version)

        self.stem = nn.Sequential(
            nn.Conv2d(self.input_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            *((ResidualBlock(channels) if backbone=="resnet" else MobileBlock(channels,kernel,expansion)) for _ in range(blocks))
        )
        
        self.policy = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, 73, kernel_size=1),
        )

        self.value = nn.Sequential(
            nn.Conv2d(channels, 8, kernel_size=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 8 * 8, 128),
            nn.ReLU(),
        )
        self.value_out = nn.Linear(128, 1 if head == "mse" else 3)
        self.plies_out = nn.Linear(128, 1) if head == "wdlp" else None

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | WDLPOutput]:
        if x.ndim != 4 or x.shape[1:] != (self.input_channels, 8, 8):
            raise ValueError(
                f"Expected input shape (batch, {self.input_channels}, 8, 8), "
                f"got {tuple(x.shape)}"
            )
        x = x.to(dtype=next(self.parameters()).dtype)
        features = self.trunk(self.stem(x))
        policy_logits = (
            self.policy(features)
            .permute(0, 2, 3, 1)
            .reshape(x.shape[0], POLICY_SIZE)
        )

        latent = self.value(features)
        value_output = self.value_out(latent)
        if self.head == "mse":
            return policy_logits, value_output.squeeze(1).tanh()

        if self.plies_out is None:
            raise RuntimeError("WDLP head is missing its plies output layer")
        return policy_logits, WDLPOutput(
            wdl_logits=value_output,
            plies_left=torch.nn.functional.softplus(self.plies_out(latent).squeeze(1)),
        )


def scalar_value(output: torch.Tensor | WDLPOutput) -> torch.Tensor:
    """Return expected value from the side-to-move perspective, in [-1, 1]."""
    if isinstance(output, WDLPOutput):
        probs = output.wdl_logits.float().softmax(dim=-1)
        return probs[:, 2] - probs[:, 0]
    return output.float()


def build_model(
    version: VersionType = "v2",
    head: ValueHead = "mse",
    channels: int = 128,
    blocks: int = 6,
    backbone: str = "resnet", kernel: str = "standard", expansion: int = 6,
) -> ChessNet:
    return ChessNet(version=version, head=head, channels=channels, blocks=blocks, backbone=backbone, kernel=kernel, expansion=expansion)
