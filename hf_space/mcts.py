"""Fast Batched MCTS with Virtual Loss for CPU (ONNX Runtime) and GPU (PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import chess
import numpy as np

from chessnet.encoding.planes import VersionType, encode_board
from chessnet.encoding.policy_map import encode_move

BatchEvalFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    s = np.sum(exps)
    if s <= 0.0 or not np.isfinite(s):
        return np.full_like(logits, 1.0 / max(1, logits.size), dtype=np.float32)
    return (exps / s).astype(np.float32, copy=False)


def _terminal_value_for_stm(board: chess.Board) -> float | None:
    """Return exact terminal value from the current side-to-move's perspective, or None."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == board.turn else -1.0


@dataclass(slots=True)
class MCTSConfig:
    simulations: int = 100
    batch_size: int = 16
    c_puct: float = 1.5
    fpu_reduction: float = 0.2
    virtual_loss: float = 1.0


@dataclass(slots=True)
class _Node:
    parent: _Node | None = None
    move_from_parent: chess.Move | None = None
    prior: float = 0.0
    visits: int = 0
    in_flight: int = 0
    # Cumulative value from the PARENT's side-to-move perspective (so PUCT reads Q = value_sum / visits).
    value_sum: float = 0.0
    nn_value: float = 0.0  # Node's own STM perspective evaluation
    expanded: bool = False
    terminal: bool = False
    terminal_value: float = 0.0  # From THIS node's STM perspective
    children: list[_Node] = field(default_factory=list)


def _expand_node(node: _Node, board: chess.Board, raw_logits: np.ndarray, nn_value: float) -> None:
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        node.terminal = True
        node.terminal_value = -1.0 if board.is_check() else 0.0
        node.expanded = True
        return

    action_ids = np.fromiter(
        (encode_move(m, board.turn) for m in legal_moves),
        dtype=np.int32,
        count=len(legal_moves),
    )
    move_logits = raw_logits[action_ids].astype(np.float32, copy=False)
    priors = _softmax_1d(move_logits)

    node.nn_value = float(nn_value)
    node.children = [
        _Node(parent=node, move_from_parent=m, prior=float(p))
        for m, p in zip(legal_moves, priors)
    ]
    node.expanded = True


def _select_child(node: _Node, c_puct: float, fpu_reduction: float, is_root: bool) -> _Node:
    total_n = node.visits + node.in_flight
    sqrt_n = math.sqrt(max(1, total_n))
    red = 0.0 if is_root else fpu_reduction
    fpu = node.nn_value - red

    best_score = -1e18
    best_child = node.children[0]
    for child in node.children:
        n_eff = child.visits + child.in_flight
        if n_eff == 0:
            q = fpu
        else:
            q = child.value_sum / n_eff
        u = c_puct * child.prior * (sqrt_n / (1.0 + n_eff))
        score = q + u
        if score > best_score:
            best_score = score
            best_child = child
    return best_child


def _apply_virtual_loss(node: _Node, virtual_loss: float) -> None:
    cur: _Node | None = node
    while cur is not None:
        cur.in_flight += 1
        # Virtual loss hurts parent's view of this child so sibling moves get explored.
        if cur.parent is not None:
            cur.value_sum -= virtual_loss
        cur = cur.parent


def _revert_virtual_loss(node: _Node, virtual_loss: float) -> None:
    cur: _Node | None = node
    while cur is not None:
        cur.in_flight -= 1
        if cur.parent is not None:
            cur.value_sum += virtual_loss
        cur = cur.parent


def _backup(node: _Node, value_for_node_stm: float) -> None:
    """Propagate evaluation up the tree, alternating sign at every ply.

    `node.value_sum` stores value from `node.parent`'s perspective, so the first
    update to `node.value_sum` receives `-value_for_node_stm`.
    """
    v = value_for_node_stm
    cur: _Node | None = node
    while cur is not None:
        cur.visits += 1
        if cur.parent is not None:
            v = -v
            cur.value_sum += v
        cur = cur.parent


def run_batched_mcts(
    root_board: chess.Board,
    version: VersionType,
    eval_batch_fn: BatchEvalFn,
    config: MCTSConfig,
) -> tuple[chess.Move, dict[str, Any]]:
    """Run PUCT MCTS with Virtual Loss batching and return `(best_move, stats)`."""
    if root_board.is_game_over(claim_draw=True):
        raise ValueError("Cannot run MCTS on a terminal board.")

    simulations = max(1, int(config.simulations))
    batch_size = max(1, int(config.batch_size))
    c_puct = float(config.c_puct)
    fpu_reduction = float(config.fpu_reduction)
    virtual_loss = float(config.virtual_loss)

    root = _Node()
    nn_evals = 0
    num_batches = 0

    # Expand root first (batch=1) so children and priors are ready immediately.
    root_feat = encode_board(root_board, version=version, dtype=np.float32)[None, ...]
    root_logits, root_vals = eval_batch_fn(root_feat)
    nn_evals += 1
    num_batches += 1
    root_val = float(root_vals[0])
    _expand_node(root, root_board, root_logits[0], root_val)
    _backup(root, root_val)

    # Shortcut if only one legal move exists.
    if len(root.children) == 1:
        only_move = root.children[0].move_from_parent
        assert only_move is not None
        return only_move, {
            "simulations": 1,
            "nn_evals": nn_evals,
            "batches": num_batches,
            "batch_size": batch_size,
            "c_puct": c_puct,
            "fpu_reduction": fpu_reduction,
            "virtual_loss": virtual_loss,
            "root_q": round(root_val, 4),
            "top_moves": [
                {
                    "uci": only_move.uci(),
                    "san": root_board.san(only_move),
                    "visits": 1,
                    "prior": 1.0,
                    "q": round(root_val, 4),
                }
            ],
        }

    done = 1  # root eval counts as simulation 1
    # Reusable board copy for fast push/pop traversals
    work_board = root_board.copy(stack=True)
    base_stack_len = len(work_board.move_stack)

    while done < simulations:
        remaining = simulations - done
        target_batch = min(batch_size, remaining)

        pending_nodes: list[_Node] = []
        pending_boards_features: list[np.ndarray] = []
        pending_boards_for_expand: list[tuple[_Node, list[chess.Move]]] = []
        pending_seen: set[int] = set()
        terminal_hits = 0

        # Allow a few extra attempts if we hit already-pending leaves or terminal nodes.
        max_attempts = target_batch * 3
        attempts = 0

        while len(pending_nodes) < target_batch and (done + terminal_hits) < simulations and attempts < max_attempts:
            attempts += 1
            node = root
            depth = 0
            while node.expanded and not node.terminal and node.children:
                child = _select_child(node, c_puct, fpu_reduction, is_root=(node is root))
                assert child.move_from_parent is not None
                work_board.push(child.move_from_parent)
                depth += 1
                node = child

            if not node.expanded:
                term_v = _terminal_value_for_stm(work_board)
                if term_v is not None:
                    node.terminal = True
                    node.terminal_value = term_v
                    node.expanded = True
                    _backup(node, term_v)
                    terminal_hits += 1
                    for _ in range(depth):
                        work_board.pop()
                    continue

            if node.terminal:
                _backup(node, node.terminal_value)
                terminal_hits += 1
                for _ in range(depth):
                    work_board.pop()
                continue

            nid = id(node)
            if nid in pending_seen:
                # Duplicate leaf even with virtual loss -> rewind and stop filling batch early.
                for _ in range(depth):
                    work_board.pop()
                break

            pending_seen.add(nid)
            _apply_virtual_loss(node, virtual_loss)
            pending_nodes.append(node)
            pending_boards_features.append(encode_board(work_board, version=version, dtype=np.float32))
            pending_boards_for_expand.append((node, work_board.move_stack[base_stack_len:].copy()))

            for _ in range(depth):
                work_board.pop()

        done += terminal_hits

        if pending_nodes:
            batch_x = np.stack(pending_boards_features, axis=0).astype(np.float32, copy=False)
            batch_logits, batch_vals = eval_batch_fn(batch_x)
            nn_evals += len(pending_nodes)
            num_batches += 1

            for i, (node, path_moves) in enumerate(pending_boards_for_expand):
                _revert_virtual_loss(node, virtual_loss)
                for m in path_moves:
                    work_board.push(m)
                val = float(batch_vals[i])
                _expand_node(node, work_board, batch_logits[i], val)
                _backup(node, val)
                for _ in range(len(path_moves)):
                    work_board.pop()

            done += len(pending_nodes)
        elif terminal_hits == 0:
            break

    # Pick move with highest visit count (tie-break by Q value then prior).
    best_child = max(
        root.children,
        key=lambda c: (c.visits, (c.value_sum / c.visits) if c.visits > 0 else -1e9, c.prior),
    )
    assert best_child.move_from_parent is not None

    ranked = sorted(
        root.children,
        key=lambda c: (c.visits, c.prior),
        reverse=True,
    )[:5]
    top_moves = []
    for c in ranked:
        if c.move_from_parent is None:
            continue
        q = (c.value_sum / c.visits) if c.visits > 0 else 0.0
        top_moves.append(
            {
                "uci": c.move_from_parent.uci(),
                "san": root_board.san(c.move_from_parent),
                "visits": int(c.visits),
                "prior": round(float(c.prior), 4),
                "q": round(float(q), 4),
            }
        )

    root_q = (
        (best_child.value_sum / best_child.visits)
        if best_child.visits > 0
        else root_val
    )
    stats = {
        "simulations": int(done),
        "nn_evals": int(nn_evals),
        "batches": int(num_batches),
        "batch_size": int(batch_size),
        "c_puct": round(c_puct, 3),
        "fpu_reduction": round(fpu_reduction, 3),
        "virtual_loss": round(virtual_loss, 3),
        "root_q": round(float(root_q), 4),
        "top_moves": top_moves,
    }
    return best_child.move_from_parent, stats
