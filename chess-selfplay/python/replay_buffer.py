"""KataGo Dynamic Sliding-Window Replay Buffer with Compact Storage & Checkpointing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mcts_cpp
import numpy as np
import torch


class DynamicReplayBuffer:
    """Expanding sliding-window replay buffer matching KataGo's window formula:

        window_size = clamp(int(base_c * (total_games ** 0.75)), min_samples, max_samples)

    Stores states compactly (float16 or uint8) to fit comfortably on Google Colab's
    12 GB RAM tier, and stores sparse policy targets as compact index/prob arrays.
    """

    def __init__(
        self,
        base_c: float = 50000.0,
        min_samples: int = 8192,
        max_samples: int = 500000,
        store_dtype: str = "float16",
        seed: int = 42,
    ) -> None:
        self.base_c = float(base_c)
        self.min_samples = int(min_samples)
        self.max_samples = int(max_samples)
        self.num_planes = int(mcts_cpp.get_num_planes())
        self.action_size = int(mcts_cpp.get_action_size())

        codec_dtype = str(mcts_cpp.get_input_dtype())
        if store_dtype == "uint8" or codec_dtype == "uint8":
            self.store_dtype = np.dtype(np.uint8)
        elif store_dtype == "float16":
            self.store_dtype = np.dtype(np.float16)
        else:
            self.store_dtype = np.dtype(np.float32)

        self.rng = np.random.default_rng(seed)

        # Lazy capacity allocation starting at min(min_samples, max_samples)
        self._cap = min(self.min_samples, self.max_samples)
        self._states = np.empty((self._cap, self.num_planes, 8, 8), dtype=self.store_dtype)
        self._outcome_z = np.empty((self._cap,), dtype=np.float32)
        self._wdl_target = np.empty((self._cap,), dtype=np.uint8)
        self._has_next_pi = np.empty((self._cap,), dtype=np.uint8)
        self._pi_indices: list[np.ndarray] = [np.empty(0, dtype=np.int32)] * self._cap
        self._pi_probs: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * self._cap
        self._next_pi_indices: list[np.ndarray] = [np.empty(0, dtype=np.int32)] * self._cap
        self._next_pi_probs: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * self._cap

        self._head = 0  # index of oldest element
        self._size = 0
        self.total_games_seen = 0

    def __len__(self) -> int:
        return self._size

    def current_window_size(self, total_games: int | None = None) -> int:
        g = self.total_games_seen if total_games is None else int(total_games)
        raw = int(self.base_c * (max(1, g) ** 0.75))
        return max(self.min_samples, min(self.max_samples, raw))

    def _grow_to(self, new_cap: int) -> None:
        new_cap = min(self.max_samples, max(new_cap, self._size))
        if new_cap <= self._cap:
            return
        new_states = np.empty((new_cap, self.num_planes, 8, 8), dtype=self.store_dtype)
        new_z = np.empty((new_cap,), dtype=np.float32)
        new_wdl = np.empty((new_cap,), dtype=np.uint8)
        new_hnp = np.empty((new_cap,), dtype=np.uint8)
        new_pi_idx = [np.empty(0, dtype=np.int32)] * new_cap
        new_pi_prb = [np.empty(0, dtype=np.float32)] * new_cap
        new_npi_idx = [np.empty(0, dtype=np.int32)] * new_cap
        new_npi_prb = [np.empty(0, dtype=np.float32)] * new_cap

        if self._size > 0:
            idxs = (self._head + np.arange(self._size)) % self._cap
            new_states[: self._size] = self._states[idxs]
            new_z[: self._size] = self._outcome_z[idxs]
            new_wdl[: self._size] = self._wdl_target[idxs]
            new_hnp[: self._size] = self._has_next_pi[idxs]
            for j, old_i in enumerate(idxs.tolist()):
                new_pi_idx[j] = self._pi_indices[old_i]
                new_pi_prb[j] = self._pi_probs[old_i]
                new_npi_idx[j] = self._next_pi_indices[old_i]
                new_npi_prb[j] = self._next_pi_probs[old_i]

        self._states = new_states
        self._outcome_z = new_z
        self._wdl_target = new_wdl
        self._has_next_pi = new_hnp
        self._pi_indices = new_pi_idx
        self._pi_probs = new_pi_prb
        self._next_pi_indices = new_npi_idx
        self._next_pi_probs = new_npi_prb
        self._cap = new_cap
        self._head = 0

    def _evict_oldest(self, n_evict: int) -> None:
        if n_evict <= 0 or self._size == 0:
            return
        n_evict = min(n_evict, self._size)
        for k in range(n_evict):
            slot = (self._head + k) % self._cap
            self._pi_indices[slot] = np.empty(0, dtype=np.int32)
            self._pi_probs[slot] = np.empty(0, dtype=np.float32)
            self._next_pi_indices[slot] = np.empty(0, dtype=np.int32)
            self._next_pi_probs[slot] = np.empty(0, dtype=np.float32)
        self._head = (self._head + n_evict) % self._cap
        self._size -= n_evict

    def add_completed_batch(self, batch: dict[str, Any], total_games: int | None = None) -> int:
        n = int(batch.get("count", 0))
        if total_games is not None:
            self.total_games_seen = int(total_games)
        if n <= 0:
            return 0

        win = self.current_window_size(self.total_games_seen)
        if self._size + n > self._cap and self._cap < win:
            self._grow_to(min(win, max(self._cap * 2, self._size + n)))

        states = batch["states"]
        if states.dtype != self.store_dtype:
            states = states.astype(self.store_dtype, copy=False)
        outcome_z = batch["outcome_z"]
        wdl_target = batch["wdl_target"]
        has_next_pi = batch["has_next_pi"]
        pi_indptr = batch["pi_indptr"]
        pi_indices = batch["pi_indices"]
        pi_probs = batch["pi_probs"]
        npi_indptr = batch["next_pi_indptr"]
        npi_indices = batch["next_pi_indices"]
        npi_probs = batch["next_pi_probs"]

        # If incoming batch exceeds window size, keep only the newest `win` samples
        start_i = max(0, n - win)
        for i in range(start_i, n):
            if self._size >= win:
                self._evict_oldest(self._size - win + 1)
            slot = (self._head + self._size) % self._cap
            self._states[slot] = states[i]
            self._outcome_z[slot] = outcome_z[i]
            self._wdl_target[slot] = wdl_target[i]
            self._has_next_pi[slot] = has_next_pi[i]

            p0, p1 = int(pi_indptr[i]), int(pi_indptr[i + 1])
            self._pi_indices[slot] = pi_indices[p0:p1].copy()
            self._pi_probs[slot] = pi_probs[p0:p1].copy()

            np0, np1 = int(npi_indptr[i]), int(npi_indptr[i + 1])
            self._next_pi_indices[slot] = npi_indices[np0:np1].copy()
            self._next_pi_probs[slot] = npi_probs[np0:np1].copy()

            self._size += 1

        # Trim if window shrank (unlikely since games grow monotonically)
        if self._size > win:
            self._evict_oldest(self._size - win)
        return n - start_i

    def sample_batch(self, batch_size: int, pin_memory: bool = False) -> dict[str, torch.Tensor]:
        if self._size == 0:
            raise RuntimeError("Cannot sample from an empty DynamicReplayBuffer.")
        offsets = self.rng.integers(0, self._size, size=batch_size, endpoint=False)
        slots = (self._head + offsets) % self._cap

        states_np = self._states[slots].astype(np.float32, copy=True)
        z_np = self._outcome_z[slots].copy()
        wdl_np = self._wdl_target[slots].copy()
        hnp_np = self._has_next_pi[slots].copy()

        pi_dense = np.zeros((batch_size, self.action_size), dtype=np.float32)
        next_pi_dense = np.zeros((batch_size, self.action_size), dtype=np.float32)

        for b, slot in enumerate(slots.tolist()):
            idx = self._pi_indices[slot]
            if idx.size > 0:
                pi_dense[b, idx] = self._pi_probs[slot]
            if hnp_np[b]:
                nidx = self._next_pi_indices[slot]
                if nidx.size > 0:
                    next_pi_dense[b, nidx] = self._next_pi_probs[slot]

        out = {
            "states": torch.from_numpy(states_np),
            "pi": torch.from_numpy(pi_dense),
            "next_pi": torch.from_numpy(next_pi_dense),
            "has_next_pi": torch.from_numpy(hnp_np),
            "outcome_z": torch.from_numpy(z_np),
            "wdl_target": torch.from_numpy(wdl_np),
        }
        if pin_memory:
            out = {k: v.pin_memory() for k, v in out.items()}
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")

        if self._size > 0:
            idxs = ((self._head + np.arange(self._size)) % self._cap).tolist()
            states = self._states[idxs]
            outcome_z = self._outcome_z[idxs]
            wdl_target = self._wdl_target[idxs]
            has_next_pi = self._has_next_pi[idxs]

            pi_lens = [self._pi_indices[i].size for i in idxs]
            npi_lens = [self._next_pi_indices[i].size for i in idxs]
            pi_indptr = np.zeros(self._size + 1, dtype=np.int64)
            np.cumsum(pi_lens, out=pi_indptr[1:])
            npi_indptr = np.zeros(self._size + 1, dtype=np.int64)
            np.cumsum(npi_lens, out=npi_indptr[1:])

            pi_indices = np.concatenate([self._pi_indices[i] for i in idxs]) if pi_indptr[-1] > 0 else np.empty(0, dtype=np.int32)
            pi_probs = np.concatenate([self._pi_probs[i] for i in idxs]) if pi_indptr[-1] > 0 else np.empty(0, dtype=np.float32)
            npi_indices = np.concatenate([self._next_pi_indices[i] for i in idxs]) if npi_indptr[-1] > 0 else np.empty(0, dtype=np.int32)
            npi_probs = np.concatenate([self._next_pi_probs[i] for i in idxs]) if npi_indptr[-1] > 0 else np.empty(0, dtype=np.float32)
        else:
            states = np.empty((0, self.num_planes, 8, 8), dtype=self.store_dtype)
            outcome_z = np.empty(0, dtype=np.float32)
            wdl_target = np.empty(0, dtype=np.uint8)
            has_next_pi = np.empty(0, dtype=np.uint8)
            pi_indptr = np.zeros(1, dtype=np.int64)
            npi_indptr = np.zeros(1, dtype=np.int64)
            pi_indices = np.empty(0, dtype=np.int32)
            pi_probs = np.empty(0, dtype=np.float32)
            npi_indices = np.empty(0, dtype=np.int32)
            npi_probs = np.empty(0, dtype=np.float32)

        with open(tmp_path, "wb") as f:
            np.savez(
                f,
                total_games_seen=np.array([self.total_games_seen], dtype=np.int64),
                states=states,
                outcome_z=outcome_z,
                wdl_target=wdl_target,
                has_next_pi=has_next_pi,
                pi_indptr=pi_indptr,
                pi_indices=pi_indices,
                pi_probs=pi_probs,
                next_pi_indptr=npi_indptr,
                next_pi_indices=npi_indices,
                next_pi_probs=npi_probs,
            )
        os.replace(tmp_path, path)

    def load(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.total_games_seen = int(data["total_games_seen"][0])
            n = int(data["states"].shape[0])
            self._size = 0
            self._head = 0
            if n == 0:
                return
            batch = {
                "count": n,
                "states": data["states"],
                "outcome_z": data["outcome_z"],
                "wdl_target": data["wdl_target"],
                "has_next_pi": data["has_next_pi"],
                "pi_indptr": data["pi_indptr"],
                "pi_indices": data["pi_indices"],
                "pi_probs": data["pi_probs"],
                "next_pi_indptr": data["next_pi_indptr"],
                "next_pi_indices": data["next_pi_indices"],
                "next_pi_probs": data["next_pi_probs"],
            }
            self.add_completed_batch(batch, total_games=self.total_games_seen)
