from __future__ import annotations

from contextlib import nullcontext

import chess
import numpy as np
import torch

from chessnet.encoding.planes import encode_board
from chessnet.encoding.policy_map import legal_move_mask
from chessnet.models.network import ChessNet, scalar_value


class NeuralPredictor:
    """Turn a ChessNet into legal-move priors and a scalar value."""

    def __init__(self, model: ChessNet) -> None:
        self.model = model
        self.model.eval()

    @torch.inference_mode()
    def predict(self, board: chess.Board) -> tuple[np.ndarray, float]:
        if board.is_game_over(claim_draw=True):
            raise ValueError("Terminal boards must be handled before prediction")

        device = next(self.model.parameters()).device
        features = encode_board(
            board,
            version=self.model.version,
            dtype=np.float32,
        )
        x = torch.from_numpy(features).unsqueeze(0).to(device)
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if device.type == "cuda"
            else nullcontext()
        )
        with autocast_context:
            logits, value_output = self.model(x)

        legal = torch.from_numpy(legal_move_mask(board)).to(device)
        if not bool(legal.any()):
            raise ValueError("Cannot predict a board with no legal moves")
        probabilities = (
            logits[0]
            .float()
            .masked_fill(~legal, -torch.inf)
            .softmax(dim=0)
        )
        value = scalar_value(value_output)[0]
        return probabilities.cpu().numpy(), float(value.item())
