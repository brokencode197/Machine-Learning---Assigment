"""Chess playing agents for Elo evaluation: Policy, AlphaZero MCTS, Stockfish."""

from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import torch

from chessnet.encoding.planes import encode_board
from chessnet.encoding.policy_map import encode_move, legal_move_mask
from chessnet.models.network import ChessNet, scalar_value


@dataclass
class AgentStats:
    """Accumulated runtime statistics for an agent across games."""

    moves_played: int = 0
    total_time_sec: float = 0.0
    total_nn_evals: int = 0
    total_simulations: int = 0

    @property
    def avg_ms_per_move(self) -> float:
        return (self.total_time_sec / max(self.moves_played, 1)) * 1000.0

    @property
    def nodes_per_sec(self) -> float:
        if self.total_simulations == 0 or self.total_time_sec <= 0.0:
            return 0.0
        return self.total_simulations / self.total_time_sec


def load_checkpoint_model(
    checkpoint_path: Path,
    device: str | torch.device = "auto",
) -> tuple[ChessNet, dict[str, Any], torch.device]:
    """Load a ChessNet checkpoint onto the target device."""
    if device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    payload = torch.load(checkpoint_path, map_location=torch_device, weights_only=True)
    model_config = dict(payload["model_config"])
    model = ChessNet(**model_config).to(torch_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, model_config, torch_device


class ChessAgent(ABC):
    """Base interface for all tournament agents."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.stats = AgentStats()

    @abstractmethod
    def _choose_move(self, board: chess.Board) -> chess.Move:
        """Select a legal move on `board` without mutating it."""

    def select_move(self, board: chess.Board) -> chess.Move:
        """Timed wrapper returning a verified legal move."""
        t0 = time.perf_counter()
        move = self._choose_move(board)
        dt = time.perf_counter() - t0
        if move not in board.legal_moves:
            raise RuntimeError(f"Agent {self.name!r} produced illegal move {move.uci()}")
        self.stats.moves_played += 1
        self.stats.total_time_sec += dt
        return move

    def close(self) -> None:
        """Release any external resources (e.g., UCI subprocess)."""


class PolicyAgent(ChessAgent):
    """0-search agent selecting argmax (or sampled) legal move from Policy head."""

    def __init__(
        self,
        name: str,
        model: ChessNet,
        temperature: float = 0.0,
        seed: int = 0,
        use_fp16: bool = False,
    ) -> None:
        super().__init__(name)
        self.model = model
        self.model.eval()
        self.device = next(model.parameters()).device
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.use_autocast = (self.device.type == "cuda") and use_fp16

    @torch.inference_mode()
    def _choose_move(self, board: chess.Board) -> chess.Move:
        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            return legal_moves[0]

        features = encode_board(board, version=self.model.version, dtype=np.float32)
        x = torch.from_numpy(features).unsqueeze(0).to(self.device)
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=self.use_autocast,
        ):
            logits, _ = self.model(x)
        self.stats.total_nn_evals += 1
        self.stats.total_simulations += 1

        legal = torch.from_numpy(legal_move_mask(board)).to(self.device)
        masked_logits = logits[0].float().masked_fill(~legal, -torch.inf)

        if self.temperature <= 1e-6:
            # Map back via legal_moves to guarantee exact move object (e.g. promotions)
            probs = masked_logits.softmax(dim=0).cpu().numpy()
            turn = board.turn
            return max(legal_moves, key=lambda mv: probs[encode_move(mv, turn)])

        scaled = (masked_logits / self.temperature).softmax(dim=0).cpu().numpy()
        turn = board.turn
        weights = np.array([scaled[encode_move(mv, turn)] for mv in legal_moves], dtype=np.float64)
        total = weights.sum()
        if total <= 0.0:
            return legal_moves[0]
        weights /= total
        idx = int(self.rng.choice(len(legal_moves), p=weights))
        return legal_moves[idx]


class _MCTSNode:
    """Node in the AlphaZero PUCT search tree.

    `value_sum` stores accumulated returns from the PARENT node's perspective,
    so `q_value = value_sum / visits` is directly maximized by the parent.
    """

    __slots__ = ("prior", "visits", "value_sum", "children", "is_expanded")

    def __init__(self, prior: float) -> None:
        self.prior: float = prior
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.children: dict[chess.Move, _MCTSNode] = {}
        self.is_expanded: bool = False

    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def _terminal_value(board: chess.Board) -> float | None:
    """Return exact terminal value in [-1, 1] from side-to-move perspective, or None."""
    if not board.is_game_over(claim_draw=True):
        return None
    if board.is_checkmate():
        return -1.0  # Side to move is checkmated -> loss for side to move
    return 0.0  # Stalemate, threefold repetition, 50-move, or insufficient material


class MCTSAgent(ChessAgent):
    """AlphaZero PUCT MCTS powered by ChessNet policy priors + WDLP scalar_value.

    Supports virtual-loss leaf batching on GPU for high throughput while
    preserving full `board.move_stack` history at every expanded leaf (critical
    for both 51-plane FX and 112-plane Lc0 models).
    """

    def __init__(
        self,
        name: str,
        model: ChessNet,
        simulations: int = 64,
        c_puct: float = 1.5,
        leaf_batch_size: int = 8,
        use_fp16: bool = False,
    ) -> None:
        super().__init__(name)
        if simulations < 1:
            raise ValueError("simulations must be >= 1")
        self.model = model
        self.model.eval()
        self.device = next(model.parameters()).device
        self.simulations = simulations
        self.c_puct = c_puct
        # Batching gives large speedup on CUDA; batch=1 avoids virtual-loss overhead on CPU
        self.leaf_batch_size = max(1, leaf_batch_size if self.device.type == "cuda" else 1)
        self.use_autocast = (self.device.type == "cuda") and use_fp16

    @torch.inference_mode()
    def _evaluate_batch(
        self,
        boards: list[chess.Board],
    ) -> list[tuple[dict[chess.Move, float], float]]:
        """Run one batched ChessNet forward pass and decode legal priors + values."""
        features = np.stack(
            [encode_board(b, version=self.model.version, dtype=np.float32) for b in boards],
            axis=0,
        )
        x = torch.from_numpy(features).to(self.device)
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=self.use_autocast,
        ):
            logits, value_out = self.model(x)

        logits_np = logits.float().cpu().numpy()
        values_np = scalar_value(value_out).cpu().numpy()
        self.stats.total_nn_evals += len(boards)

        outputs: list[tuple[dict[chess.Move, float], float]] = []
        for i, board in enumerate(boards):
            legal_moves = list(board.legal_moves)
            turn = board.turn
            move_indices = np.fromiter(
                (encode_move(mv, turn) for mv in legal_moves),
                dtype=np.int64,
                count=len(legal_moves),
            )
            raw = logits_np[i, move_indices]
            raw = raw - np.max(raw)
            exp_vals = np.exp(raw)
            denom = float(exp_vals.sum())
            if denom <= 0.0:
                probs = np.full(len(legal_moves), 1.0 / len(legal_moves), dtype=np.float64)
            else:
                probs = exp_vals / denom
            priors = {mv: float(p) for mv, p in zip(legal_moves, probs)}
            outputs.append((priors, float(values_np[i])))
        return outputs

    def _select_child(self, node: _MCTSNode) -> tuple[chess.Move, _MCTSNode]:
        sqrt_n = math.sqrt(max(node.visits, 1))
        c_puct = self.c_puct
        best_score = -1e18
        best_move: chess.Move | None = None
        best_child: _MCTSNode | None = None
        for move, child in node.children.items():
            q = child.value_sum / child.visits if child.visits > 0 else 0.0
            u = c_puct * child.prior * sqrt_n / (1.0 + child.visits)
            score = q + u
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child
        assert best_move is not None and best_child is not None
        return best_move, best_child

    @staticmethod
    def _backpropagate(path: list[_MCTSNode], leaf_value: float) -> None:
        """Backpropagate `leaf_value` (from leaf side-to-move perspective)."""
        val_for_parent = -leaf_value
        for node in reversed(path):
            node.visits += 1
            node.value_sum += val_for_parent
            val_for_parent = -val_for_parent

    def _choose_move(self, board: chess.Board) -> chess.Move:
        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            return legal_moves[0]

        root = _MCTSNode(prior=1.0)
        # Expand root immediately with 1 NN call
        priors, root_v = self._evaluate_batch([board])[0]
        root.children = {mv: _MCTSNode(prior=p) for mv, p in priors.items()}
        root.is_expanded = True
        root.visits = 1
        root.value_sum = -root_v

        work_board = board.copy(stack=True)
        done = 1
        target = self.simulations
        virtual_loss = 1.0

        while done < target:
            batch_budget = min(self.leaf_batch_size, target - done)
            pending_paths: list[list[_MCTSNode]] = []
            pending_boards: list[chess.Board] = []
            pending_nodes: list[_MCTSNode] = []
            seen_leaf_ids: set[int] = set()
            terminal_updates: list[tuple[list[_MCTSNode], float]] = []

            for _ in range(batch_budget):
                node = root
                path: list[_MCTSNode] = [root]
                pushed = 0

                while node.is_expanded and node.children:
                    move, child = self._select_child(node)
                    work_board.push(move)
                    pushed += 1
                    node = child
                    path.append(node)

                term = _terminal_value(work_board)
                if term is not None:
                    # Apply immediate terminal backup (no virtual loss needed)
                    terminal_updates.append((path, term))
                    for _ in range(pushed):
                        work_board.pop()
                    done += 1
                    continue

                # Avoid duplicating the exact same unexpanded leaf in one batch
                nid = id(node)
                if nid in seen_leaf_ids:
                    for _ in range(pushed):
                        work_board.pop()
                    break

                seen_leaf_ids.add(nid)
                # Apply temporary virtual loss so next descent explores another branch
                for n_path in path:
                    n_path.visits += 1
                    n_path.value_sum -= virtual_loss

                pending_paths.append(path)
                pending_nodes.append(node)
                pending_boards.append(work_board.copy(stack=True))

                for _ in range(pushed):
                    work_board.pop()
                done += 1

            for path, term_v in terminal_updates:
                self._backpropagate(path, term_v)

            if pending_boards:
                evals = self._evaluate_batch(pending_boards)
                for path, leaf_node, (leaf_priors, leaf_v) in zip(
                    pending_paths, pending_nodes, evals
                ):
                    # Undo temporary virtual loss
                    for n_path in path:
                        n_path.visits -= 1
                        n_path.value_sum += virtual_loss

                    if not leaf_node.is_expanded:
                        leaf_node.children = {
                            mv: _MCTSNode(prior=p) for mv, p in leaf_priors.items()
                        }
                        leaf_node.is_expanded = True
                    self._backpropagate(path, leaf_v)

        self.stats.total_simulations += done

        # Select most visited child at root (tie-break by Q-value, then prior)
        best_move = max(
            root.children.items(),
            key=lambda kv: (kv[1].visits, kv[1].q_value(), kv[1].prior),
        )[0]
        return best_move


class StockfishAgent(ChessAgent):
    """Calibrated Stockfish UCI engine anchor (e.g., UCI_LimitStrength + UCI_Elo)."""

    def __init__(
        self,
        name: str,
        engine_path: Path,
        uci_elo: int | None = None,
        skill_level: int | None = None,
        movetime_sec: float = 0.05,
        nodes: int | None = None,
        depth: int | None = None,
        threads: int = 1,
        hash_mb: int = 16,
    ) -> None:
        super().__init__(name)
        self.engine_path = Path(engine_path)
        self.uci_elo = uci_elo
        self.skill_level = skill_level
        self.movetime_sec = movetime_sec
        self.nodes = nodes
        self.depth = depth

        self._engine = chess.engine.SimpleEngine.popen_uci(str(self.engine_path))
        config: dict[str, Any] = {"Threads": threads, "Hash": hash_mb}
        if uci_elo is not None:
            config["UCI_LimitStrength"] = True
            config["UCI_Elo"] = int(uci_elo)
        elif skill_level is not None:
            config["Skill Level"] = int(skill_level)
        self._engine.configure(config)

    def _choose_move(self, board: chess.Board) -> chess.Move:
        limit = chess.engine.Limit(
            time=self.movetime_sec if (self.nodes is None and self.depth is None) else None,
            nodes=self.nodes,
            depth=self.depth,
        )
        result = self._engine.play(board, limit)
        if result.move is None:
            raise RuntimeError(f"Stockfish {self.name!r} returned no move on {board.fen()}")
        self.stats.total_simulations += 1
        return result.move

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            finally:
                self._engine = None  # type: ignore[assignment]


class RandomLegalAgent(ChessAgent):
    """Uniform random legal move agent (lower-bound sanity baseline)."""

    def __init__(self, name: str = "Random", seed: int = 0) -> None:
        super().__init__(name)
        self._rng = random.Random(seed)

    def _choose_move(self, board: chess.Board) -> chess.Move:
        return self._rng.choice(list(board.legal_moves))
