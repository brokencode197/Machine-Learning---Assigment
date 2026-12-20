"""[HOT-SWAPPABLE BOUNDARY] Model Adapters for Inference & Training Loss.

All model-specific architecture, input preprocessing, output unpacking, and loss
computation live here. Queries `mcts_cpp` dynamically for `NUM_PLANES` and
`ACTION_SIZE` so no board/action constants are ever hardcoded.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import sys
from typing import Any

import mcts_cpp
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


class BaseModelAdapter(ABC):
    """Abstract adapter bridging the C++ MCTS engine & training loop to any PyTorch model."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.num_planes: int = int(mcts_cpp.get_num_planes())
        self.action_size: int = int(mcts_cpp.get_action_size())

    @abstractmethod
    def infer(self, batch_gpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run batched inference on GPU/CPU tensor of shape (B, C, 8, 8).

        Returns:
            policy_logits: float32 tensor (B, ACTION_SIZE)
            scalar_value:  float32 tensor (B,) in [-1, 1] from side-to-move perspective
        """

    @abstractmethod
    def compute_loss(
        self, batch_dict: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute training loss & scalar metrics dict from a replay batch."""

    def parameters(self):
        return []

    def train_mode(self) -> None:
        pass

    def eval_mode(self) -> None:
        pass

    @abstractmethod
    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        """Persist model weights (and optional training metadata)."""

    @abstractmethod
    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Restore model weights and return saved metadata dict."""


class MockModelAdapter(BaseModelAdapter):
    """Zero-GPU-cost adapter returning uniform logits and fast material-balance value.

    Ideal for C++ engine unit tests and pure CPU/MCTS NPS benchmarking.
    """

    def __init__(self, device: torch.device | str = "cpu", use_material_heuristic: bool = True) -> None:
        super().__init__(device)
        self.use_material_heuristic = use_material_heuristic

    @torch.inference_mode()
    def infer(self, batch_gpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = batch_gpu.shape[0]
        policy_logits = torch.zeros(
            (bsz, self.action_size), dtype=torch.float32, device=batch_gpu.device
        )
        if self.use_material_heuristic and batch_gpu.shape[1] >= 12:
            # Planes 0..4 = P1 (P,N,B,R,Q), Planes 6..10 = P2 (P,N,B,R,Q)
            x = batch_gpu.float()
            weights = torch.tensor(
                [1.0, 3.0, 3.2, 5.0, 9.0], dtype=torch.float32, device=batch_gpu.device
            ).view(1, 5, 1, 1)
            p1_mat = (x[:, 0:5] * weights).sum(dim=(1, 2, 3))
            p2_mat = (x[:, 6:11] * weights).sum(dim=(1, 2, 3))
            scalar_value = torch.tanh((p1_mat - p2_mat) * 0.15)
        else:
            scalar_value = torch.zeros((bsz,), dtype=torch.float32, device=batch_gpu.device)
        return policy_logits, scalar_value

    def compute_loss(
        self, batch_dict: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        zero = torch.zeros((), device=self.device, requires_grad=True)
        return zero, {"total_loss": 0.0}

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"adapter": "mock", "extra": extra or {}}, path)

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return payload.get("extra", {})


# =============================================================================
# KataGo-style Global Pooling Residual Network (DummyResNetAdapter)
# =============================================================================
class GlobalPoolResBlock(nn.Module):
    """Residual block with KataGo Global Mean/Max Pooling conditioning."""

    def __init__(self, channels: int, use_global_pool: bool = True) -> None:
        super().__init__()
        self.use_global_pool = use_global_pool
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        if use_global_pool:
            # Split global pool channels (channels // 2) -> mean + max -> project back to channels
            g_ch = max(16, channels // 2)
            self.g_conv = nn.Conv2d(channels, g_ch, kernel_size=1, bias=False)
            self.g_bn = nn.BatchNorm2d(g_ch)
            self.g_fc = nn.Linear(g_ch * 2, channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        if self.use_global_pool:
            g = F.relu(self.g_bn(self.g_conv(out)), inplace=True)
            g_mean = g.mean(dim=(2, 3))
            g_max = g.amax(dim=(2, 3))
            g_proj = self.g_fc(torch.cat([g_mean, g_max], dim=1)).unsqueeze(-1).unsqueeze(-1)
            out = out + g_proj
        out = self.bn2(self.conv2(out))
        return F.relu(x + out, inplace=True)


class KataGoChessNet(nn.Module):
    """Compact KataGo-style ResNet with Policy, WDL Value, and Opponent Policy heads."""

    def __init__(
        self,
        in_planes: int,
        action_size: int,
        channels: int = 128,
        num_blocks: int = 6,
        use_global_pool: bool = True,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [GlobalPoolResBlock(channels, use_global_pool=use_global_pool) for _ in range(num_blocks)]
        )

        # Policy head: 1x1 conv -> flatten -> linear (supports arbitrary ACTION_SIZE cleanly)
        pol_ch = 32
        self.pol_head = nn.Sequential(
            nn.Conv2d(channels, pol_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(pol_ch),
            nn.ReLU(inplace=True),
        )
        self.pol_fc = nn.Linear(pol_ch * 64, action_size)

        # Opponent Policy head (auxiliary next_pi prediction)
        self.opp_pol_head = nn.Sequential(
            nn.Conv2d(channels, pol_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(pol_ch),
            nn.ReLU(inplace=True),
        )
        self.opp_pol_fc = nn.Linear(pol_ch * 64, action_size)

        # WDL Value head: 3 logits [Loss, Draw, Win]
        val_ch = 32
        self.val_conv = nn.Sequential(
            nn.Conv2d(channels, val_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(val_ch),
            nn.ReLU(inplace=True),
        )
        self.val_fc = nn.Sequential(
            nn.Linear(val_ch * 64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)

        p = self.pol_head(h).flatten(1)
        policy_logits = self.pol_fc(p)

        op = self.opp_pol_head(h).flatten(1)
        opp_policy_logits = self.opp_pol_fc(op)

        v = self.val_conv(h).flatten(1)
        wdl_logits = self.val_fc(v)
        return policy_logits, wdl_logits, opp_policy_logits


class DummyResNetAdapter(BaseModelAdapter):
    """Adapter wrapping `KataGoChessNet` with WDL value, opponent policy, and soft policy losses."""

    def __init__(
        self,
        device: torch.device | str = "cuda",
        channels: int = 128,
        num_blocks: int = 6,
        use_global_pool: bool = True,
        loss_cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(device)
        self.model = KataGoChessNet(
            in_planes=self.num_planes,
            action_size=self.action_size,
            channels=channels,
            num_blocks=num_blocks,
            use_global_pool=use_global_pool,
        ).to(self.device)

        cfg = loss_cfg or {}
        self.policy_weight = float(cfg.get("policy_weight", 1.0))
        self.value_weight = float(cfg.get("value_weight", 1.5))
        self.opp_policy_weight = float(cfg.get("opp_policy_weight", 0.15))
        self.soft_policy_weight = float(cfg.get("soft_policy_weight", 0.25))
        self.soft_policy_temp = float(cfg.get("soft_policy_temp", 4.0))

    def parameters(self):
        return self.model.parameters()

    def train_mode(self) -> None:
        self.model.train()

    def eval_mode(self) -> None:
        self.model.eval()

    @torch.inference_mode()
    def infer(self, batch_gpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        x = batch_gpu.float()
        policy_logits, wdl_logits, _ = self.model(x)
        # wdl_logits order: [Loss (0), Draw (1), Win (2)]
        wdl_probs = F.softmax(wdl_logits.float(), dim=-1)
        scalar_value = wdl_probs[:, 2] - wdl_probs[:, 0]
        return policy_logits.float(), scalar_value

    def compute_loss(
        self, batch_dict: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        states = batch_dict["states"].to(self.device, non_blocking=True).float()
        pi_target = batch_dict["pi"].to(self.device, non_blocking=True).float()
        wdl_target = batch_dict["wdl_target"].to(self.device, non_blocking=True).long()
        next_pi_target = batch_dict["next_pi"].to(self.device, non_blocking=True).float()
        has_next_pi = batch_dict["has_next_pi"].to(self.device, non_blocking=True).float()

        policy_logits, wdl_logits, opp_policy_logits = self.model(states)

        # 1. Policy Cross-Entropy (soft target distribution pi)
        log_probs = F.log_softmax(policy_logits.float(), dim=-1)
        policy_loss = -(pi_target * log_probs).sum(dim=-1).mean()

        # 2. WDL Cross-Entropy (0=loss, 1=draw, 2=win)
        value_loss = F.cross_entropy(wdl_logits.float(), wdl_target)

        # 3. Auxiliary Soft Policy Loss: target proportional to pi^(1/T) over non-zero entries
        if self.soft_policy_weight > 0.0:
            inv_t = 1.0 / max(1.0, self.soft_policy_temp)
            nonzero_mask = pi_target > 0
            soft_target = torch.where(
                nonzero_mask,
                torch.pow(pi_target.clamp(min=1e-12), inv_t),
                torch.zeros_like(pi_target),
            )
            soft_sum = soft_target.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            soft_target = soft_target / soft_sum
            soft_policy_loss = -(soft_target * log_probs).sum(dim=-1).mean()
        else:
            soft_policy_loss = torch.zeros((), device=self.device)

        # 4. Auxiliary Opponent Policy Loss (masked by has_next_pi)
        if self.opp_policy_weight > 0.0 and has_next_pi.sum() > 0:
            opp_log_probs = F.log_softmax(opp_policy_logits.float(), dim=-1)
            per_sample_opp = -(next_pi_target * opp_log_probs).sum(dim=-1)
            opp_loss = (per_sample_opp * has_next_pi).sum() / has_next_pi.sum().clamp(min=1.0)
        else:
            opp_loss = torch.zeros((), device=self.device)

        total_loss = (
            self.policy_weight * policy_loss
            + self.value_weight * value_loss
            + self.soft_policy_weight * soft_policy_loss
            + self.opp_policy_weight * opp_loss
        )

        metrics = {
            "total_loss": float(total_loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "soft_policy_loss": float(soft_policy_loss.detach().item()),
            "opp_policy_loss": float(opp_loss.detach().item()),
        }
        return total_loss, metrics

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "adapter": "dummy_resnet",
                "num_planes": self.num_planes,
                "action_size": self.action_size,
                "model_state": self.model.state_dict(),
                "extra": extra or {},
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state"])
        return payload.get("extra", {})


# =============================================================================
# Main-Repo Supervised ChessNet Adapter (e.g. M2 / M4 with version="v2")
# =============================================================================
def _import_chessnet():
    repo_src = Path(__file__).resolve().parent.parent.parent / "src"
    if repo_src.is_dir() and str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    from chessnet.models import ChessNet, WDLPOutput, scalar_value  # noqa: PLC0415

    return ChessNet, WDLPOutput, scalar_value


def _extract_chessnet_model_config(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": str(raw.get("version", "v2")),
        "head": str(raw.get("head", "wdlp")),
        "channels": int(raw.get("channels", 96)),
        "blocks": int(raw.get("blocks", 6)),
        "backbone": str(raw.get("backbone", "mobilenet")),
        "kernel": str(raw.get("kernel", "krb")),
        "expansion": int(raw.get("expansion", 6)),
    }


class ChessNetAdapter(BaseModelAdapter):
    """Adapter for main-repo `ChessNet` models (compatible with `scripts/train.py` checkpoints)."""

    def __init__(
        self,
        device: torch.device | str = "cuda",
        model_config: dict[str, Any] | None = None,
        loss_cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(device)
        ChessNet, WDLPOutput, scalar_value = _import_chessnet()
        self._ChessNet = ChessNet
        self._WDLPOutput = WDLPOutput
        self._scalar_value = scalar_value

        self.model_config = _extract_chessnet_model_config(model_config or {})
        self.model = self._build_model(self.model_config)

        cfg = loss_cfg or {}
        self.policy_weight = float(cfg.get("policy_weight", 1.0))
        self.value_weight = float(cfg.get("value_weight", 1.5))
        self.soft_policy_weight = float(cfg.get("soft_policy_weight", 0.25))
        self.soft_policy_temp = float(cfg.get("soft_policy_temp", 4.0))

    def _build_model(self, model_config: dict[str, Any]) -> nn.Module:
        model = self._ChessNet(**model_config).to(self.device)
        if model.input_channels != self.num_planes:
            raise ValueError(
                f"ChessNet version={model_config['version']!r} expects {model.input_channels} planes, "
                f"but mcts_cpp codec.hpp is compiled for {self.num_planes} planes. "
                "Use a v2 (51-plane) model such as M2/M4 or update cpp/codec.hpp."
            )
        return model

    def parameters(self):
        return self.model.parameters()

    def train_mode(self) -> None:
        self.model.train()

    def eval_mode(self) -> None:
        self.model.eval()

    @torch.inference_mode()
    def infer(self, batch_gpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        x = batch_gpu.float()
        policy_logits, value_output = self.model(x)
        scalar_val = self._scalar_value(value_output).float()
        return policy_logits.float(), scalar_val

    def compute_loss(
        self, batch_dict: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        states = batch_dict["states"].to(self.device, non_blocking=True).float()
        pi_target = batch_dict["pi"].to(self.device, non_blocking=True).float()
        wdl_target = batch_dict["wdl_target"].to(self.device, non_blocking=True).long()
        outcome_z = batch_dict["outcome_z"].to(self.device, non_blocking=True).float()

        policy_logits, value_output = self.model(states)

        log_probs = F.log_softmax(policy_logits.float(), dim=-1)
        policy_loss = -(pi_target * log_probs).sum(dim=-1).mean()

        if isinstance(value_output, self._WDLPOutput):
            value_loss = F.cross_entropy(value_output.wdl_logits.float(), wdl_target)
        else:
            value_loss = F.mse_loss(value_output.float(), outcome_z)

        if self.soft_policy_weight > 0.0:
            inv_t = 1.0 / max(1.0, self.soft_policy_temp)
            nonzero_mask = pi_target > 0
            soft_target = torch.where(
                nonzero_mask,
                torch.pow(pi_target.clamp(min=1e-12), inv_t),
                torch.zeros_like(pi_target),
            )
            soft_sum = soft_target.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            soft_target = soft_target / soft_sum
            soft_policy_loss = -(soft_target * log_probs).sum(dim=-1).mean()
        else:
            soft_policy_loss = torch.zeros((), device=self.device)

        total_loss = (
            self.policy_weight * policy_loss
            + self.value_weight * value_loss
            + self.soft_policy_weight * soft_policy_loss
        )
        metrics = {
            "total_loss": float(total_loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": float(value_loss.detach().item()),
            "soft_policy_loss": float(soft_policy_loss.detach().item()),
        }
        return total_loss, metrics

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "adapter": "chessnet",
                "num_planes": self.num_planes,
                "action_size": self.action_size,
                "model_config": dict(self.model_config),
                "model_state_dict": self.model.state_dict(),
                "extra": extra or {},
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if "model_config" in payload and isinstance(payload["model_config"], dict):
            ckpt_cfg = _extract_chessnet_model_config(payload["model_config"])
            if ckpt_cfg != self.model_config:
                self.model_config = ckpt_cfg
                self.model = self._build_model(self.model_config)
        state_dict = payload.get("model_state_dict") or payload.get("model_state")
        if state_dict is None:
            raise KeyError(
                f"Checkpoint {path} has neither 'model_state_dict' nor 'model_state'."
            )
        self.model.load_state_dict(state_dict)
        return payload.get("extra", {})


def build_adapter(name: str, cfg: dict[str, Any], device: torch.device | str) -> BaseModelAdapter:
    """Factory to instantiate a configured model adapter."""
    name_l = name.lower()
    if name_l == "mock":
        return MockModelAdapter(device=device)
    if name_l == "dummy_resnet":
        mcfg = cfg.get("model", {})
        lcfg = cfg.get("loss", {})
        return DummyResNetAdapter(
            device=device,
            channels=int(mcfg.get("channels", 128)),
            num_blocks=int(mcfg.get("num_blocks", 6)),
            use_global_pool=bool(mcfg.get("se_or_global_pool", True)),
            loss_cfg=lcfg,
        )
    if name_l in ("chessnet", "custom"):
        mcfg = dict(cfg.get("model", {}))
        lcfg = cfg.get("loss", {})
        model_cfg: dict[str, Any] | None = mcfg.get("chessnet_config")
        if model_cfg is None and mcfg.get("model_config_path"):
            with open(mcfg["model_config_path"], "r", encoding="utf-8") as f:
                model_cfg = yaml.safe_load(f)
        return ChessNetAdapter(device=device, model_config=model_cfg, loss_cfg=lcfg)
    raise ValueError(f"Unknown adapter '{name}'. Expected mock | dummy_resnet | chessnet | custom.")
