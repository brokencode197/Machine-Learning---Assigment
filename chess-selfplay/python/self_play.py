"""High-throughput Ping-Pong Double-Buffered Self-Play Runner.

Uses 2 independent C++ SelfPlayEngine instances (engine_a, engine_b) and
2 sets of pinned host buffers + CUDA streams/events to overlap GPU forward
passes with CPU MCTS selection, expansion, and backup.
"""

from __future__ import annotations

import time
from typing import Any

import mcts_cpp
import numpy as np
import torch
from tqdm import tqdm

from .model_adapter import BaseModelAdapter


def _numpy_dtype_from_str(name: str) -> np.dtype:
    if name == "float32":
        return np.dtype(np.float32)
    if name == "uint8":
        return np.dtype(np.uint8)
    raise ValueError(f"Unsupported codec input dtype: {name!r}")


def _torch_dtype_from_str(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "uint8":
        return torch.uint8
    raise ValueError(f"Unsupported codec input dtype: {name!r}")


def build_engine_config(engine_cfg: dict[str, Any], num_games: int, seed_offset: int = 0) -> mcts_cpp.EngineConfig:
    cfg = mcts_cpp.EngineConfig()
    cfg.num_games = int(num_games)
    cfg.n_full = int(engine_cfg.get("n_full", 400))
    cfg.n_fast = int(engine_cfg.get("n_fast", 64))
    cfg.p_full = float(engine_cfg.get("p_full", 0.25))
    cfg.c_puct = float(engine_cfg.get("c_puct", 1.5))
    cfg.fpu_reduction = float(engine_cfg.get("fpu_reduction", 0.2))
    cfg.root_fpu_reduction = float(engine_cfg.get("root_fpu_reduction", 0.0))
    cfg.dirichlet_alpha = float(engine_cfg.get("dirichlet_alpha", 0.3))
    cfg.dirichlet_eps = float(engine_cfg.get("dirichlet_eps", 0.25))
    cfg.enable_forced_playouts = bool(engine_cfg.get("enable_forced_playouts", True))
    cfg.forced_playout_k = float(engine_cfg.get("forced_playout_k", 2.0))
    cfg.enable_policy_pruning = bool(engine_cfg.get("enable_policy_pruning", True))
    cfg.temp_moves = int(engine_cfg.get("temp_moves", 30))
    cfg.opening_temperature = float(engine_cfg.get("opening_temperature", 1.0))
    cfg.max_game_plies = int(engine_cfg.get("max_game_plies", 400))
    cfg.initial_arena_reserve = int(engine_cfg.get("initial_arena_reserve", 8192))
    cfg.max_arena_shrink_cap = int(engine_cfg.get("max_arena_shrink_cap", 65536))
    cfg.seed = int(engine_cfg.get("seed", 42)) + seed_offset
    return cfg


class _PinnedSlotBuffers:
    """Pinned host buffers + NumPy views for zero-copy C++ <-> PyTorch transfer."""

    def __init__(self, max_batch: int, num_planes: int, action_size: int, input_dtype_str: str, pin: bool) -> None:
        t_dtype = _torch_dtype_from_str(input_dtype_str)
        self.in_tensor = torch.empty(
            (max_batch, num_planes, 8, 8), dtype=t_dtype, pin_memory=pin
        )
        self.pol_tensor = torch.empty(
            (max_batch, action_size), dtype=torch.float32, pin_memory=pin
        )
        self.val_tensor = torch.empty(
            (max_batch,), dtype=torch.float32, pin_memory=pin
        )
        self.in_np: np.ndarray = self.in_tensor.numpy()
        self.pol_np: np.ndarray = self.pol_tensor.numpy()
        self.val_np: np.ndarray = self.val_tensor.numpy()


class PingPongSelfPlayRunner:
    """Double-buffered self-play runner overlapping GPU inference and CPU MCTS."""

    def __init__(
        self,
        engine_cfg: dict[str, Any],
        adapter: BaseModelAdapter,
        device: torch.device | str = "cuda",
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        self.adapter = adapter
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self.amp_dtype = amp_dtype

        self.num_planes = int(mcts_cpp.get_num_planes())
        self.action_size = int(mcts_cpp.get_action_size())
        self.input_dtype_str = str(mcts_cpp.get_input_dtype())

        total_games = max(2, int(engine_cfg.get("num_games", 64)))
        games_a = total_games // 2
        games_b = total_games - games_a
        self.total_games = total_games

        self.engine_a = mcts_cpp.SelfPlayEngine(build_engine_config(engine_cfg, games_a, seed_offset=0))
        self.engine_b = mcts_cpp.SelfPlayEngine(build_engine_config(engine_cfg, games_b, seed_offset=1000003))

        self.buf_a = _PinnedSlotBuffers(games_a, self.num_planes, self.action_size, self.input_dtype_str, pin=self.use_cuda)
        self.buf_b = _PinnedSlotBuffers(games_b, self.num_planes, self.action_size, self.input_dtype_str, pin=self.use_cuda)

        if self.use_cuda:
            self.infer_stream = torch.cuda.Stream(device=self.device)
            self.event_a = torch.cuda.Event()
            self.event_b = torch.cuda.Event()
        else:
            self.infer_stream = None
            self.event_a = None
            self.event_b = None

    def _launch_infer(
        self,
        bsz: int,
        buf: _PinnedSlotBuffers,
        event: torch.cuda.Event | None,
    ) -> None:
        if bsz <= 0:
            return
        if not self.use_cuda:
            x = buf.in_tensor[:bsz].to(self.device)
            pol, val = self.adapter.infer(x)
            buf.pol_tensor[:bsz].copy_(pol)
            buf.val_tensor[:bsz].copy_(val)
            return

        with torch.cuda.stream(self.infer_stream):
            x_gpu = buf.in_tensor[:bsz].to(self.device, non_blocking=True)
            if self.amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    pol_gpu, val_gpu = self.adapter.infer(x_gpu)
            else:
                pol_gpu, val_gpu = self.adapter.infer(x_gpu)
            buf.pol_tensor[:bsz].copy_(pol_gpu.float(), non_blocking=True)
            buf.val_tensor[:bsz].copy_(val_gpu.float(), non_blocking=True)
            if event is not None:
                event.record(self.infer_stream)

    def _sync_event(self, event: torch.cuda.Event | None) -> None:
        if self.use_cuda and event is not None:
            event.synchronize()

    def get_total_games_finished(self) -> int:
        sa = self.engine_a.get_stats()
        sb = self.engine_b.get_stats()
        return int(sa["total_games_finished"]) + int(sb["total_games_finished"])

    def get_stats(self) -> dict[str, int]:
        sa = self.engine_a.get_stats()
        sb = self.engine_b.get_stats()
        return {k: int(sa[k]) + int(sb[k]) for k in sa.keys()}

    def pop_completed_samples(self) -> dict[str, Any]:
        da = self.engine_a.pop_completed_samples()
        db = self.engine_b.pop_completed_samples()
        ca = int(da["count"])
        cb = int(db["count"])
        if ca == 0 and cb == 0:
            return da
        if ca == 0:
            return db
        if cb == 0:
            return da

        pi_offset = int(da["pi_indices"].shape[0])
        npi_offset = int(da["next_pi_indices"].shape[0])
        return {
            "count": ca + cb,
            "states": np.concatenate([da["states"], db["states"]], axis=0),
            "outcome_z": np.concatenate([da["outcome_z"], db["outcome_z"]], axis=0),
            "wdl_target": np.concatenate([da["wdl_target"], db["wdl_target"]], axis=0),
            "has_next_pi": np.concatenate([da["has_next_pi"], db["has_next_pi"]], axis=0),
            "pi_indptr": np.concatenate([da["pi_indptr"], db["pi_indptr"][1:] + pi_offset], axis=0),
            "pi_indices": np.concatenate([da["pi_indices"], db["pi_indices"]], axis=0),
            "pi_probs": np.concatenate([da["pi_probs"], db["pi_probs"]], axis=0),
            "next_pi_indptr": np.concatenate(
                [da["next_pi_indptr"], db["next_pi_indptr"][1:] + npi_offset], axis=0
            ),
            "next_pi_indices": np.concatenate([da["next_pi_indices"], db["next_pi_indices"]], axis=0),
            "next_pi_probs": np.concatenate([da["next_pi_probs"], db["next_pi_probs"]], axis=0),
        }

    def run_batches(
        self,
        num_ping_pong_steps: int,
        show_progress: bool = False,
        progress_desc: str = "Ping-Pong",
    ) -> dict[str, int]:
        """Run `num_ping_pong_steps` ping-pong rounds (mainly for NPS benchmarking)."""
        self.adapter.eval_mode()
        stats_start = self.get_stats()
        t_start = time.perf_counter()
        bsz_a = self.engine_a.select_batch(self.buf_a.in_np)
        if bsz_a > 0:
            self._launch_infer(bsz_a, self.buf_a, self.event_a)

        pbar = (
            tqdm(total=num_ping_pong_steps, desc=progress_desc, unit="step", leave=False)
            if show_progress
            else None
        )
        try:
            for step_i in range(1, num_ping_pong_steps + 1):
                bsz_b = self.engine_b.select_batch(self.buf_b.in_np)
                if bsz_a > 0:
                    self._sync_event(self.event_a)
                if bsz_b > 0:
                    self._launch_infer(bsz_b, self.buf_b, self.event_b)

                if bsz_a > 0:
                    self.engine_a.expand_and_backup_batch(bsz_a, self.buf_a.pol_np, self.buf_a.val_np)
                bsz_a = self.engine_a.select_batch(self.buf_a.in_np)

                if bsz_b > 0:
                    self._sync_event(self.event_b)
                if bsz_a > 0:
                    self._launch_infer(bsz_a, self.buf_a, self.event_a)

                if bsz_b > 0:
                    self.engine_b.expand_and_backup_batch(bsz_b, self.buf_b.pol_np, self.buf_b.val_np)

                if pbar is not None:
                    pbar.update(1)
                    if step_i % 5 == 0 or step_i == num_ping_pong_steps:
                        cur = self.get_stats()
                        dt = max(1e-6, time.perf_counter() - t_start)
                        evals = cur["total_nn_evals"] - stats_start["total_nn_evals"]
                        moves = cur["total_moves_played"] - stats_start["total_moves_played"]
                        games = cur["total_games_finished"] - stats_start["total_games_finished"]
                        pbar.set_postfix(nps=f"{evals / dt:,.0f}", moves=moves, games=games)

            if bsz_a > 0:
                self._sync_event(self.event_a)
                self.engine_a.expand_and_backup_batch(bsz_a, self.buf_a.pol_np, self.buf_a.val_np)
        finally:
            if pbar is not None:
                pbar.close()

        return self.get_stats()

    def collect_games(
        self,
        target_new_games: int,
        max_steps: int = 200000,
        show_progress: bool = False,
        progress_desc: str = "Self-Play",
    ) -> dict[str, Any]:
        """Run ping-pong self-play until at least `target_new_games` finish."""
        self.adapter.eval_mode()
        target_new_games = max(1, int(target_new_games))
        stats_start = self.get_stats()
        start_games = stats_start["total_games_finished"]
        goal = start_games + target_new_games
        t_start = time.perf_counter()
        last_update_t = t_start
        reported_games = 0

        bsz_a = self.engine_a.select_batch(self.buf_a.in_np)
        if bsz_a > 0:
            self._launch_infer(bsz_a, self.buf_a, self.event_a)

        pbar = (
            tqdm(total=target_new_games, desc=progress_desc, unit="game", leave=False)
            if show_progress
            else None
        )
        steps = 0
        try:
            while self.get_total_games_finished() < goal and steps < max_steps:
                steps += 1
                bsz_b = self.engine_b.select_batch(self.buf_b.in_np)
                if bsz_a > 0:
                    self._sync_event(self.event_a)
                if bsz_b > 0:
                    self._launch_infer(bsz_b, self.buf_b, self.event_b)

                if bsz_a > 0:
                    self.engine_a.expand_and_backup_batch(bsz_a, self.buf_a.pol_np, self.buf_a.val_np)

                if self.get_total_games_finished() >= goal:
                    bsz_a = 0
                else:
                    bsz_a = self.engine_a.select_batch(self.buf_a.in_np)

                if bsz_b > 0:
                    self._sync_event(self.event_b)
                if bsz_a > 0:
                    self._launch_infer(bsz_a, self.buf_a, self.event_a)

                if bsz_b > 0:
                    self.engine_b.expand_and_backup_batch(bsz_b, self.buf_b.pol_np, self.buf_b.val_np)

                if pbar is not None:
                    now = time.perf_counter()
                    if steps == 1 or (now - last_update_t) >= 0.25:
                        cur = self.get_stats()
                        done_games = min(target_new_games, cur["total_games_finished"] - start_games)
                        if done_games > reported_games:
                            pbar.update(done_games - reported_games)
                            reported_games = done_games
                        dt = max(1e-6, now - t_start)
                        evals = cur["total_nn_evals"] - stats_start["total_nn_evals"]
                        moves = cur["total_moves_played"] - stats_start["total_moves_played"]
                        w = cur["white_wins"] - stats_start["white_wins"]
                        d = cur["draws"] - stats_start["draws"]
                        b = cur["black_wins"] - stats_start["black_wins"]
                        pbar.set_postfix(
                            moves=moves,
                            evals=f"{evals:,}",
                            nps=f"{evals / dt:,.0f}",
                            wdl=f"{w}/{d}/{b}",
                        )
                        last_update_t = now

            if bsz_a > 0:
                self._sync_event(self.event_a)
                self.engine_a.expand_and_backup_batch(bsz_a, self.buf_a.pol_np, self.buf_a.val_np)

            if pbar is not None:
                cur = self.get_stats()
                done_games = min(target_new_games, cur["total_games_finished"] - start_games)
                if done_games > reported_games:
                    pbar.update(done_games - reported_games)
        finally:
            if pbar is not None:
                pbar.close()

        return self.pop_completed_samples()
