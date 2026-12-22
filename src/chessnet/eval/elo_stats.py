"""Statistical Elo estimation: Pentanomial CI/LOS and Bradley-Terry MLE.

Implements the two gold-standard statistical estimators used in modern
computer chess testing (Fishtest / Fastchess pentanomial model, and
Ordo-style Bradley-Terry maximum likelihood with pair-cluster bootstrap CI).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

# Normal quantile for two-sided 95% confidence interval.
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class PairOutcome:
    """Result of one color-swapped opening pair between player_a and player_b.

    `score_a_as_white` and `score_a_as_black` are each in {0.0, 0.5, 1.0}
    from player_a's perspective.
    """

    player_a: str
    player_b: str
    opening_eco: str
    opening_name: str
    score_a_as_white: float
    score_a_as_black: float

    @property
    def pair_score_a(self) -> float:
        """Total score for player_a across the two games, in {0.0, 0.5, 1.0, 1.5, 2.0}."""
        return self.score_a_as_white + self.score_a_as_black

    @property
    def pentanomial_bucket(self) -> int:
        """Index in 0..4 corresponding to (LL, LD, DD/WL, WD, WW) for player_a."""
        return int(round(self.pair_score_a * 2))


@dataclass(frozen=True)
class PentanomialStats:
    """Pairwise match statistics computed under the Pentanomial model."""

    player_a: str
    player_b: str
    pairs: int
    games: int
    wins_a: int
    draws: int
    losses_a: int
    # Counts for pair score in {0.0, 0.5, 1.0, 1.5, 2.0} -> [LL, LD, DD+WL, WD, WW]
    pentanomial: tuple[int, int, int, int, int]
    score_rate: float
    elo_diff: float
    elo_ci95_low: float
    elo_ci95_high: float
    elo_error_margin: float
    los: float  # Likelihood of Superiority P(true score > 0.5)


@dataclass(frozen=True)
class PairwiseResult:
    """Compact summary of a head-to-head match."""

    stats: PentanomialStats


@dataclass(frozen=True)
class RatingEstimate:
    """Bradley-Terry MLE Elo rating with pair-cluster bootstrap 95% CI."""

    player: str
    elo: float
    ci95_low: float
    ci95_high: float
    error_margin: float
    games: int
    score_rate: float
    is_anchor: bool


def score_to_elo(score: float, clamp: float = 1e-4) -> float:
    """Convert expected score p in (0, 1) to logistic Elo difference."""
    p = min(max(score, clamp), 1.0 - clamp)
    return -400.0 * math.log10((1.0 / p) - 1.0)


def elo_to_score(elo_diff: float) -> float:
    """Convert logistic Elo difference to expected score in (0, 1)."""
    return 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def pentanomial_stats(
    player_a: str,
    player_b: str,
    pair_outcomes: Sequence[PairOutcome],
) -> PentanomialStats:
    """Compute Pentanomial Elo difference, 95% CI, and LOS for A vs B.

    Under paired openings, each pair yields a score X_i in {0, 0.25, 0.5, 0.75, 1.0}
    (normalized by 2 games/pair). Treating each opening pair as an independent
    sample accounts for opening difficulty and white-advantage covariance.
    """
    counts = [0, 0, 0, 0, 0]
    wins_a = 0
    draws = 0
    losses_a = 0

    for pair in pair_outcomes:
        if pair.player_a == player_a and pair.player_b == player_b:
            s1, s2 = pair.score_a_as_white, pair.score_a_as_black
        elif pair.player_a == player_b and pair.player_b == player_a:
            s1, s2 = 1.0 - pair.score_a_as_white, 1.0 - pair.score_a_as_black
        else:
            continue

        bucket = int(round((s1 + s2) * 2))
        counts[bucket] += 1
        for s in (s1, s2):
            if s > 0.75:
                wins_a += 1
            elif s < 0.25:
                losses_a += 1
            else:
                draws += 1

    n_pairs = sum(counts)
    n_games = 2 * n_pairs
    if n_pairs == 0:
        raise ValueError(f"No pair outcomes found for {player_a} vs {player_b}")

    # Normalized pair scores y_k = k / 4 in {0.0, 0.25, 0.5, 0.75, 1.0}
    probs = [c / n_pairs for c in counts]
    mean = sum((k / 4.0) * p for k, p in enumerate(probs))

    # Sample variance across pairs with small-sample Bessel correction when n_pairs > 1
    var_pop = sum((((k / 4.0) - mean) ** 2) * p for k, p in enumerate(probs))
    var = var_pop * (n_pairs / (n_pairs - 1)) if n_pairs > 1 else var_pop
    se = math.sqrt(max(var, 0.0) / n_pairs)

    # Regularized Laplace-like fallback when sample is 100% unanimous (0% or 100%)
    # so Elo & CI stay finite and honest about sample size.
    if mean <= 0.0 or mean >= 1.0:
        # Jeffreys / Wilson boundary score for extreme outcomes
        p_eff = (mean * n_games + 0.5) / (n_games + 1.0)
        elo_diff = score_to_elo(p_eff)
        # Wilson 95% interval on pair-level score
        z2 = Z_95 * Z_95
        denom = 1.0 + z2 / n_pairs
        center = (mean + z2 / (2.0 * n_pairs)) / denom
        half = (Z_95 * math.sqrt((mean * (1.0 - mean) + z2 / (4.0 * n_pairs)) / n_pairs)) / denom
        low_p = max(1e-4, center - half)
        high_p = min(1.0 - 1e-4, center + half)
        ci_low = score_to_elo(low_p)
        ci_high = score_to_elo(high_p)
        los = 1.0 if mean >= 1.0 else 0.0
    else:
        elo_diff = score_to_elo(mean)
        low_p = max(1e-4, mean - Z_95 * se)
        high_p = min(1.0 - 1e-4, mean + Z_95 * se)
        ci_low = score_to_elo(low_p)
        ci_high = score_to_elo(high_p)
        los = _norm_cdf((mean - 0.5) / se) if se > 1e-12 else (1.0 if mean > 0.5 else 0.0)

    margin = 0.5 * (ci_high - ci_low)
    return PentanomialStats(
        player_a=player_a,
        player_b=player_b,
        pairs=n_pairs,
        games=n_games,
        wins_a=wins_a,
        draws=draws,
        losses_a=losses_a,
        pentanomial=(counts[0], counts[1], counts[2], counts[3], counts[4]),
        score_rate=mean,
        elo_diff=elo_diff,
        elo_ci95_low=ci_low,
        elo_ci95_high=ci_high,
        elo_error_margin=margin,
        los=los,
    )


def _solve_bt_ratings(
    players: Sequence[str],
    win_matrix: np.ndarray,
    game_matrix: np.ndarray,
    anchors: Mapping[str, float],
    prior_strength: float = 0.05,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve logistic Bradley-Terry MLE via damped Newton-Raphson.

    `win_matrix[i, j]` is the total score (wins + 0.5*draws) of player i vs j.
    `game_matrix[i, j]` is the total games played between i and j.
    `anchors` fixes known player ratings (e.g. Stockfish UCI_Elo or baseline=0).
    A tiny weak Gaussian prior (`prior_strength`, equivalent to ~0.05 virtual
    draw against the mean rating) ensures finite convergence even if a player
    scores 0% or 100% against all opponents.
    """
    n = len(players)
    scale = math.log(10.0) / 400.0
    anchor_idx = {players.index(p): float(val) for p, val in anchors.items() if p in players}

    # Initialize ratings: anchors at exact values, free players at mean anchor
    mean_anchor = float(np.mean(list(anchor_idx.values()))) if anchor_idx else 0.0
    r = np.full(n, mean_anchor, dtype=np.float64)
    for idx, val in anchor_idx.items():
        r[idx] = val

    free = [i for i in range(n) if i not in anchor_idx]
    if not free:
        return r

    # Prior variance in Elo^2: very weak (sigma = 800 Elo -> only regularizes 0%/100% scores)
    prior_lambda = prior_strength * (scale**2) / 4.0

    for _ in range(max_iter):
        # Pairwise expected scores P[i, j] = sigmoid(scale * (r_i - r_j))
        diff = scale * (r[:, None] - r[None, :])
        diff = np.clip(diff, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-diff))

        # Gradient and negative Hessian of log-likelihood wrt r (in Elo units)
        # L = sum_{i<j} [ w_ij * log p_ij + w_ji * log p_ji ] - 0.5 * prior_lambda * sum (r_i - mean)^2
        grad = scale * np.sum(win_matrix - game_matrix * p, axis=1) - prior_lambda * (r - mean_anchor)

        w_hess = (scale**2) * game_matrix * p * (1.0 - p)
        hess = -w_hess.copy()
        np.fill_diagonal(hess, np.sum(w_hess, axis=1) + prior_lambda)

        g_free = grad[free]
        h_free = hess[np.ix_(free, free)]

        try:
            step = np.linalg.solve(h_free + 1e-10 * np.eye(len(free)), g_free)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(h_free, g_free, rcond=None)[0]

        # Cap step size per iteration for guaranteed stability
        max_step = float(np.max(np.abs(step))) if len(step) else 0.0
        if max_step > 200.0:
            step *= 200.0 / max_step

        for k, idx in enumerate(free):
            r[idx] += step[k]

        if max_step < tol:
            break

    return r


def bradley_terry_elo(
    pair_outcomes: Sequence[PairOutcome],
    anchors: Mapping[str, float] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    prior_strength: float = 0.05,
) -> list[RatingEstimate]:
    """Estimate multi-player Elo ratings with Pair-Cluster Bootstrap 95% CI.

    Resampling is done at the color-swapped opening-pair level (within each
    matchup), matching the statistical independence assumptions of Pentanomial
    testing and Ordo's error estimation.
    """
    if not pair_outcomes:
        raise ValueError("pair_outcomes must be non-empty")

    player_set: set[str] = set()
    for pair in pair_outcomes:
        player_set.add(pair.player_a)
        player_set.add(pair.player_b)
    players = sorted(player_set)
    idx_of = {p: i for i, p in enumerate(players)}
    n = len(players)

    if not anchors:
        anchors = {players[0]: 0.0}

    # Group pairs by unordered matchup so bootstrap preserves per-matchup sample size
    by_matchup: dict[tuple[int, int], list[float]] = {}
    for pair in pair_outcomes:
        ia, ib = idx_of[pair.player_a], idx_of[pair.player_b]
        if ia < ib:
            key = (ia, ib)
            score_low = pair.pair_score_a  # out of 2.0
        else:
            key = (ib, ia)
            score_low = 2.0 - pair.pair_score_a
        by_matchup.setdefault(key, []).append(score_low)

    win_mat = np.zeros((n, n), dtype=np.float64)
    game_mat = np.zeros((n, n), dtype=np.float64)
    for (i, j), scores in by_matchup.items():
        s_i = float(sum(scores))
        g = 2.0 * len(scores)
        win_mat[i, j] = s_i
        win_mat[j, i] = g - s_i
        game_mat[i, j] = g
        game_mat[j, i] = g

    point_ratings = _solve_bt_ratings(
        players=players,
        win_matrix=win_mat,
        game_matrix=game_mat,
        anchors=anchors,
        prior_strength=prior_strength,
    )

    # Pair-cluster bootstrap for 95% confidence intervals
    rng = np.random.default_rng(seed)
    boot_samples = np.empty((n_bootstrap, n), dtype=np.float64)
    matchup_arrays = {key: np.asarray(vals, dtype=np.float64) for key, vals in by_matchup.items()}

    for b in range(n_bootstrap):
        b_win = np.zeros((n, n), dtype=np.float64)
        for (i, j), arr in matchup_arrays.items():
            m = len(arr)
            draw_idx = rng.integers(0, m, size=m)
            s_i = float(arr[draw_idx].sum())
            g = 2.0 * m
            b_win[i, j] = s_i
            b_win[j, i] = g - s_i
        boot_samples[b] = _solve_bt_ratings(
            players=players,
            win_matrix=b_win,
            game_matrix=game_mat,
            anchors=anchors,
            prior_strength=prior_strength,
        )

    estimates: list[RatingEstimate] = []
    for i, player in enumerate(players):
        games = int(round(float(game_mat[i].sum())))
        score = float(win_mat[i].sum()) / max(games, 1)
        is_anchor = player in anchors
        if is_anchor:
            ci_low = float(point_ratings[i])
            ci_high = float(point_ratings[i])
        else:
            ci_low = float(np.percentile(boot_samples[:, i], 2.5))
            ci_high = float(np.percentile(boot_samples[:, i], 97.5))
        estimates.append(
            RatingEstimate(
                player=player,
                elo=float(point_ratings[i]),
                ci95_low=ci_low,
                ci95_high=ci_high,
                error_margin=0.5 * (ci_high - ci_low),
                games=games,
                score_rate=score,
                is_anchor=is_anchor,
            )
        )

    estimates.sort(key=lambda est: est.elo, reverse=True)
    return estimates


def format_elo_delta(stats: PentanomialStats) -> str:
    """Human-readable summary string e.g. '+142.3 ± 38.1 Elo (LOS 99.8%)'."""
    return (
        f"{stats.elo_diff:+.1f} ± {stats.elo_error_margin:.1f} Elo "
        f"[95% CI: {stats.elo_ci95_low:+.1f}, {stats.elo_ci95_high:+.1f}] "
        f"(LOS {stats.los * 100.0:.1f}%)"
    )
