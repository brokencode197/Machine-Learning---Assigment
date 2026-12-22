"""Opposite-Colored Bishops (OCB) endgame benchmark from Czech et al. (2024).

Exact 20 Wikipedia endgame positions from Table 11 of 2304.14918v2.pdf (p. 17),
testing whether the model's value head recognizes fortress draws (|v| close to 0)
while still confidently identifying winning OCB positions (|v| close to 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import chess
import numpy as np
import torch

from chessnet.encoding.planes import encode_board
from chessnet.models.network import ChessNet, WDLPOutput, scalar_value

GroundTruth = Literal["DRAW", "WHITE WIN", "BLACK WIN"]


@dataclass(frozen=True)
class OCBPosition:
    index: int
    fen: str
    ground_truth: GroundTruth
    paper_az_eval: float
    paper_fx_eval: float


@dataclass(frozen=True)
class OCBPositionResult:
    index: int
    fen: str
    ground_truth: GroundTruth
    side_to_move: str
    value: float
    abs_value: float
    wdl_probs: tuple[float, float, float] | None
    expected_sign: int  # 0 for draw, +1 if side-to-move wins, -1 if side-to-move loses
    sign_correct: bool | None


@dataclass(frozen=True)
class OCBSummary:
    model_name: str
    mean_abs_draws: float  # lower is better (ideal = 0.0)
    mean_abs_wins: float  # higher is better (ideal = 1.0)
    win_sign_accuracy: float
    positions: tuple[OCBPositionResult, ...]


# Paper 1 Table 11 aggregate baselines (Czech et al., 2024, p. 17)
PAPER1_REFERENCE = {
    "AlphaZero (Paper 1)": {"mean_abs_draws": 0.4472, "mean_abs_wins": 0.5192},
    "AlphaZero-FX (Paper 1)": {"mean_abs_draws": 0.3988, "mean_abs_wins": 0.5186},
}

# Exact 20 FENs from 2304.14918v2.pdf Table 11 (15 draws + 5 wins)
OCB_POSITIONS: tuple[OCBPosition, ...] = (
    OCBPosition(1, "8/2k1b3/2P5/3KP2B/8/8/8/8 w - - 0 56", "DRAW", 0.3332, 0.2025),
    OCBPosition(2, "8/3k4/8/2pK4/8/4b1p1/8/5B2 w - - 0 56", "DRAW", -0.4940, -0.2304),
    OCBPosition(3, "5k2/8/8/7p/1b1p4/8/B7/5K2 b - - 0 56", "DRAW", 0.4385, 0.2500),
    OCBPosition(4, "8/2b1k3/8/1B1PP3/3K4/8/8/8 w - - 0 56", "DRAW", 0.4313, 0.4561),
    OCBPosition(5, "8/2k5/4Bp2/2b1p1p1/4K2p/7P/8/8 b - - 0 56", "DRAW", 0.1648, 0.2121),
    OCBPosition(6, "8/8/8/5B2/1p3b2/2k1p3/8/5K2 w - - 0 56", "DRAW", -0.6412, -0.4157),
    OCBPosition(7, "8/3k4/p2P4/2P4p/2bB4/P6P/5K2/8 w - - 0 56", "DRAW", 0.3874, 0.4465),
    OCBPosition(8, "7b/4k2P/6K1/2p2P2/7P/1B6/8/8 b - - 0 56", "DRAW", -0.6286, -0.6233),
    OCBPosition(9, "4k2b/7P/5PK1/7P/8/1B6/8/8 w - - 0 56", "DRAW", 0.7649, 0.8562),
    OCBPosition(10, "8/5pK1/4k3/6B1/5PbP/6P1/8/8 b - - 0 56", "DRAW", -0.4810, -0.4294),
    OCBPosition(11, "2r3k1/5ppp/p7/5q2/3P4/b2B2P1/P1R2P1P/5QK1 b - - 0 56", "DRAW", -0.5099, -0.5594),
    OCBPosition(12, "5k2/5pp1/p6p/5B2/3P4/6P1/P3KP1P/2b5 w - - 0 56", "DRAW", 0.3222, 0.4718),
    OCBPosition(13, "3b4/p4B1p/8/6k1/6P1/8/1P3PK1/8 w - - 0 56", "DRAW", 0.2920, 0.0783),
    OCBPosition(14, "6B1/4b3/7p/3Pk2P/6PP/7K/8/8 w - - 0 56", "DRAW", 0.4867, 0.5590),
    OCBPosition(15, "8/8/8/7p/2p5/5K1k/2Bb4/8 w - - 0 56", "DRAW", -0.3318, -0.1916),
    OCBPosition(16, "3R4/4BK1k/r5p1/2P2bP1/8/8/8/8 w - - 0 56", "WHITE WIN", 0.8304, 0.8714),
    OCBPosition(17, "8/2k1b3/2P5/3K1P1B/8/8/8/8 w - - 0 56", "WHITE WIN", 0.4072, 0.3321),
    OCBPosition(18, "3k1b2/8/3PP3/1B1K4/8/8/8/8 w - - 0 56", "WHITE WIN", 0.7121, 0.8229),
    OCBPosition(19, "8/2k5/2P1K3/6p1/5p2/2b2B1P/6P1/8 b - - 0 56", "WHITE WIN", -0.2412, -0.1441),
    OCBPosition(20, "8/8/4b1p1/2Bp3p/5P1P/1pK1Pk2/8/8 b - - 0 56", "BLACK WIN", 0.4053, 0.4225),
)


@torch.inference_mode()
def evaluate_ocb_endgames(model: ChessNet, model_name: str) -> OCBSummary:
    """Evaluate a ChessNet checkpoint on all 20 Table 11 OCB endgame positions."""
    model.eval()
    device = next(model.parameters()).device

    boards = [chess.Board(pos.fen) for pos in OCB_POSITIONS]
    batch_np = np.stack(
        [encode_board(b, version=model.version, dtype=np.float32) for b in boards],
        axis=0,
    )
    x = torch.from_numpy(batch_np).to(device)
    _, value_output = model(x)
    values = scalar_value(value_output).cpu().numpy()

    wdl_probs_all: np.ndarray | None = None
    if isinstance(value_output, WDLPOutput):
        wdl_probs_all = value_output.wdl_logits.float().softmax(dim=-1).cpu().numpy()

    results: list[OCBPositionResult] = []
    draw_abs: list[float] = []
    win_abs: list[float] = []
    win_sign_hits = 0

    for idx, (pos, board) in enumerate(zip(OCB_POSITIONS, boards)):
        val = float(values[idx])
        abs_val = abs(val)
        side = "white" if board.turn == chess.WHITE else "black"

        if pos.ground_truth == "DRAW":
            expected_sign = 0
            sign_correct = None
            draw_abs.append(abs_val)
        else:
            winner_is_white = pos.ground_truth == "WHITE WIN"
            expected_sign = 1 if (winner_is_white == (board.turn == chess.WHITE)) else -1
            sign_correct = (val > 0.0 and expected_sign == 1) or (val < 0.0 and expected_sign == -1)
            win_abs.append(abs_val)
            if sign_correct:
                win_sign_hits += 1

        wdl_tuple = None
        if wdl_probs_all is not None:
            p = wdl_probs_all[idx]
            wdl_tuple = (float(p[0]), float(p[1]), float(p[2]))

        results.append(
            OCBPositionResult(
                index=pos.index,
                fen=pos.fen,
                ground_truth=pos.ground_truth,
                side_to_move=side,
                value=val,
                abs_value=abs_val,
                wdl_probs=wdl_tuple,
                expected_sign=expected_sign,
                sign_correct=sign_correct,
            )
        )

    return OCBSummary(
        model_name=model_name,
        mean_abs_draws=float(np.mean(draw_abs)),
        mean_abs_wins=float(np.mean(win_abs)),
        win_sign_accuracy=float(win_sign_hits / max(len(win_abs), 1)),
        positions=tuple(results),
    )
