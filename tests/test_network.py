import numpy as np
import pytest

torch = pytest.importorskip("torch")

import chess

from chessnet.encoding.planes import VersionType, get_num_planes
from chessnet.encoding.policy_map import POLICY_SIZE, legal_move_mask
from chessnet.models import (
    ChessNet,
    NeuralPredictor,
    ValueHead,
    WDLPOutput,
    scalar_value,
)
from chessnet.training import supervised_losses


@pytest.mark.parametrize(
    ("version", "head"),
    [("v1", "mse"), ("v2", "wdlp")],
)
def test_network_forward_matches_dataset_contract(
    version: VersionType, head: ValueHead
) -> None:
    model = ChessNet(version=version, head=head, channels=8, blocks=1)
    planes = torch.zeros((2, get_num_planes(version), 8, 8), dtype=torch.float16)

    policy_logits, value_output = model(planes)
    assert policy_logits.shape == (2, POLICY_SIZE)

    batch = {
        "policy": torch.tensor([0, POLICY_SIZE - 1]),
        "wdl": torch.tensor([0, 2]),
        "value": torch.tensor([-1.0, 1.0]),
        "plies_left": torch.tensor([0.5, 1.0]),
    }
    losses = supervised_losses(policy_logits, value_output, batch)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    if head == "mse":
        assert isinstance(value_output, torch.Tensor)
        assert value_output.shape == (2,)
        assert torch.all(value_output.abs() <= 1)
    else:
        assert isinstance(value_output, WDLPOutput)
        assert value_output.wdl_logits.shape == (2, 3)
        assert value_output.plies_left.shape == (2,)
        assert scalar_value(value_output).shape == (2,)
        assert torch.isfinite(losses["plies_loss"])


def test_wdl_scalar_uses_dataset_loss_draw_win_order() -> None:
    output = WDLPOutput(
        wdl_logits=torch.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0]]),
        plies_left=torch.zeros(2),
    )
    values = scalar_value(output)
    assert values[0] < 0
    assert values[1] > 0


def test_neural_predictor_masks_illegal_moves() -> None:
    model = ChessNet(version="v2", head="wdlp", channels=8, blocks=1)
    board = chess.Board()
    before = board.fen()

    probabilities, value = NeuralPredictor(model).predict(board)
    legal = legal_move_mask(board)

    assert probabilities.shape == (POLICY_SIZE,)
    assert np.isclose(probabilities.sum(), 1.0)
    assert np.all(probabilities[~legal] == 0.0)
    assert -1.0 <= value <= 1.0
    assert board.fen() == before


def test_network_rejects_wrong_input_shape() -> None:
    model = ChessNet(version="v1", channels=8, blocks=1)
    with pytest.raises(ValueError, match="Expected input shape"):
        model(torch.zeros((1, 39, 8, 8)))


def test_illegal_logits_do_not_affect_loss_rank_or_gradients() -> None:
    batch = {
        "legal_mask": torch.tensor([[True, True, False, False, False, False, False]]),
        "policy": torch.tensor([0]),
        "value": torch.tensor([0.0]),
    }
    for illegal_score in (-100.0, 100.0):
        logits = torch.tensor([[2.0, 1.0] + [illegal_score] * 5], requires_grad=True)
        losses = supervised_losses(logits, torch.zeros(1), batch)
        expected = torch.nn.functional.cross_entropy(logits[:, :2], batch["policy"])
        torch.testing.assert_close(losses["policy_loss"], expected)
        assert losses["policy_top1_correct"] == losses["policy_top5_correct"] == 1
        losses["loss"].backward()
        assert logits.grad[:, 2:].count_nonzero() == 0
