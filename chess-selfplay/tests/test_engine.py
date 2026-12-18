"""Automated unit tests for the C++17 Bitboard & Flat-Arena MCTS engine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import mcts_cpp  # noqa: E402


def _make_cfg(**overrides) -> mcts_cpp.EngineConfig:
    cfg = mcts_cpp.EngineConfig()
    cfg.num_games = 1
    cfg.n_full = 16
    cfg.n_fast = 4
    cfg.p_full = 1.0
    cfg.c_puct = 1.5
    cfg.fpu_reduction = 0.2
    cfg.root_fpu_reduction = 0.0
    cfg.dirichlet_eps = 0.0
    cfg.enable_forced_playouts = False
    cfg.enable_policy_pruning = False
    cfg.temp_moves = 0
    cfg.max_game_plies = 200
    cfg.seed = 123
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _step_uniform_until_done(engine: mcts_cpp.SelfPlayEngine, max_steps: int = 500) -> None:
    g = engine.num_games
    c = mcts_cpp.get_num_planes()
    a = mcts_cpp.get_action_size()
    in_buf = np.zeros((g, c, 8, 8), dtype=np.float32)
    pol_buf = np.zeros((g, a), dtype=np.float32)
    val_buf = np.zeros((g,), dtype=np.float32)
    for _ in range(max_steps):
        bsz = engine.select_batch(in_buf)
        if bsz > 0:
            engine.expand_and_backup_batch(bsz, pol_buf, val_buf)


def test_mate_in_one_and_sign_backup():
    """Verify checkmate terminal detection, CPU-only terminal visits, and exact minimax sign backup."""
    # 1. Exact alternating sign backup on a non-terminal 2-step search
    start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    cfg_sign = _make_cfg(num_games=1, n_full=10, p_full=1.0, dirichlet_eps=0.0, temp_moves=0)
    eng_sign = mcts_cpp.SelfPlayEngine(cfg_sign)
    eng_sign.set_game_fen(0, start_fen)

    c = mcts_cpp.get_num_planes()
    a = mcts_cpp.get_action_size()
    in_buf = np.zeros((1, c, 8, 8), dtype=np.float32)
    pol_buf = np.zeros((1, a), dtype=np.float32)
    val_buf = np.zeros((1,), dtype=np.float32)

    # Step 1: root evaluation = 0.0 -> root_visits=1, root_q=0.0
    bsz = eng_sign.select_batch(in_buf)
    assert bsz == 1
    val_buf[0] = 0.0
    eng_sign.expand_and_backup_batch(bsz, pol_buf, val_buf)

    # Step 2: first child evaluated from Black's perspective as -0.8 -> White's q_parent = +0.8
    bsz = eng_sign.select_batch(in_buf)
    assert bsz == 1
    val_buf[0] = -0.8
    eng_sign.expand_and_backup_batch(bsz, pol_buf, val_buf)

    info = eng_sign.get_game_root_info(0)
    assert info["root_visits"] == 2
    assert info["root_q"] == pytest.approx(0.4, abs=1e-5)  # (0.0 + 0.8) / 2
    visited_q = [q for v, q in zip(info["child_visits"], info["child_q_parent"]) if v == 1]
    assert len(visited_q) == 1
    assert visited_q[0] == pytest.approx(0.8, abs=1e-5)

    # 2. Mate-in-1 detection: Qe1-e8# is immediate checkmate; CPU handles terminal visits
    mate_fen = "6k1/5ppp/8/8/8/8/5PPP/4Q1K1 w - - 0 1"
    cfg = _make_cfg(num_games=1, n_full=40, p_full=1.0, dirichlet_eps=0.0, temp_moves=0)
    engine = mcts_cpp.SelfPlayEngine(cfg)
    engine.set_game_fen(0, mate_fen)
    val_buf[0] = 0.0

    for _ in range(45):
        bsz = engine.select_batch(in_buf)
        if bsz > 0:
            engine.expand_and_backup_batch(bsz, pol_buf, val_buf)
        if engine.get_stats()["total_games_finished"] >= 1:
            break

    stats = engine.get_stats()
    assert stats["total_games_finished"] == 1
    assert stats["total_moves_played"] == 1
    assert stats["white_wins"] == 1
    assert stats["black_wins"] == 0
    # Once Qe8# is found, remaining visits up to n_full=40 happen on CPU without NN evals
    assert stats["total_nn_evals"] < 40

    samples = engine.pop_completed_samples()
    assert samples["count"] == 1
    assert samples["outcome_z"][0] == pytest.approx(1.0)
    assert samples["wdl_target"][0] == 2


def test_black_mate_and_stalemate_handling():
    """Verify Black checkmate outcome sign and immediate stalemate draw handling."""
    # Black to move: Qe8-e1# is checkmate for Black
    black_mate_fen = "4q1k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"
    cfg = _make_cfg(num_games=1, n_full=40, p_full=1.0, dirichlet_eps=0.0, temp_moves=0)
    engine = mcts_cpp.SelfPlayEngine(cfg)
    engine.set_game_fen(0, black_mate_fen)

    c = mcts_cpp.get_num_planes()
    a = mcts_cpp.get_action_size()
    in_buf = np.zeros((1, c, 8, 8), dtype=np.float32)
    pol_buf = np.zeros((1, a), dtype=np.float32)
    val_buf = np.zeros((1,), dtype=np.float32)

    for _ in range(60):
        bsz = engine.select_batch(in_buf)
        if bsz > 0:
            engine.expand_and_backup_batch(bsz, pol_buf, val_buf)
        if engine.get_stats()["total_games_finished"] >= 1:
            break

    stats = engine.get_stats()
    assert stats["black_wins"] == 1
    samples = engine.pop_completed_samples()
    assert samples["count"] >= 1
    # Sample was Black to move and Black won -> outcome_z == +1.0 for STM!
    assert samples["outcome_z"][0] == pytest.approx(1.0)
    assert samples["wdl_target"][0] == 2

    # Stalemate position at root -> CPU finishes game immediately without crashing
    stalemate_fen = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
    engine2 = mcts_cpp.SelfPlayEngine(_make_cfg(num_games=1, n_full=4, p_full=1.0))
    engine2.set_game_fen(0, stalemate_fen)
    # First select_batch sees stalemate root, finishes game (draws=1), resets to STARTPOS, selects STARTPOS!
    bsz = engine2.select_batch(in_buf)
    assert bsz == 1
    assert engine2.get_stats()["draws"] == 1


def test_pcr_records_only_full_searches():
    """Verify Playout Cap Randomization ratio and that Fast Search moves are NOT saved."""
    cfg = _make_cfg(
        num_games=8,
        n_full=12,
        n_fast=4,
        p_full=0.25,
        max_game_plies=24,
        dirichlet_eps=0.25,
        seed=777,
    )
    engine = mcts_cpp.SelfPlayEngine(cfg)
    _step_uniform_until_done(engine, max_steps=600)

    stats = engine.get_stats()
    samples = engine.pop_completed_samples()
    total_searches = stats["total_full_searches"] + stats["total_fast_searches"]
    assert total_searches > 100
    full_ratio = stats["total_full_searches"] / total_searches
    assert 0.15 < full_ratio < 0.35

    # Only finished games' Full Searches are in completed samples; check count <= total_full_searches
    # and > 0, and far smaller than total_moves_played.
    assert 0 < samples["count"] <= stats["total_full_searches"]
    assert samples["count"] < stats["total_moves_played"] * 0.5


def test_forced_playouts_and_policy_pruning():
    """Verify Forced Playouts & Policy Pruning produce valid legal distributions summing to 1.0."""
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    cfg = _make_cfg(
        num_games=1,
        n_full=60,
        p_full=1.0,
        enable_forced_playouts=True,
        forced_playout_k=4.0,
        enable_policy_pruning=True,
        dirichlet_eps=0.25,
        temp_moves=0,
        max_game_plies=2,
    )
    engine = mcts_cpp.SelfPlayEngine(cfg)
    engine.set_game_fen(0, fen)
    legal_ids = set(mcts_cpp.get_legal_action_ids(fen))

    c = mcts_cpp.get_num_planes()
    a = mcts_cpp.get_action_size()
    in_buf = np.zeros((1, c, 8, 8), dtype=np.float32)
    pol_buf = np.zeros((1, a), dtype=np.float32)
    # Give slight logit boost to Nf3-g5 (or any legal move) so there is a clear best move
    best_move_id = mcts_cpp.encode_uci_move(fen, "f1b5")
    pol_buf[0, best_move_id] = 3.0
    val_buf = np.zeros((1,), dtype=np.float32)

    for _ in range(250):
        bsz = engine.select_batch(in_buf)
        if bsz > 0:
            engine.expand_and_backup_batch(bsz, pol_buf, val_buf)
        if engine.get_stats()["total_games_finished"] >= 1:
            break

    samples = engine.pop_completed_samples()
    assert samples["count"] >= 1

    # Inspect first recorded sample's pruned policy pi
    p0, p1 = int(samples["pi_indptr"][0]), int(samples["pi_indptr"][1])
    indices = samples["pi_indices"][p0:p1]
    probs = samples["pi_probs"][p0:p1]

    assert len(indices) >= 1
    assert set(indices.tolist()).issubset(legal_ids)
    assert np.all(probs > 0.0)
    assert np.sum(probs) == pytest.approx(1.0, abs=1e-5)
    # With strong prior on f1b5, pruning should strip single-visit forced-playout noise
    assert len(indices) < len(legal_ids)
    assert best_move_id in set(indices.tolist())


def test_arena_memory_stays_bounded():
    """Verify Flat Arena compaction & reset keep memory strictly bounded over many games."""
    cfg = _make_cfg(
        num_games=4,
        n_full=16,
        n_fast=6,
        p_full=0.5,
        max_game_plies=16,
        initial_arena_reserve=512,
        max_arena_shrink_cap=4096,
    )
    engine = mcts_cpp.SelfPlayEngine(cfg)
    _step_uniform_until_done(engine, max_steps=600)

    stats = engine.get_stats()
    assert stats["total_games_finished"] >= 8
    sizes = engine.get_arena_sizes()
    caps = engine.get_arena_capacities()
    assert all(s < 4096 for s in sizes)
    assert all(cap <= 4096 for cap in caps)
