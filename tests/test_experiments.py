import io
import chess
import chess.pgn
import numpy as np
import torch
from chessnet.models.network import ChessNet
from chessnet.data.preprocess import extract_game_records
from chessnet.data.storage import decode_record
from chessnet.encoding.planes import encode_board
from chessnet.models.blocks import ChessDepthwise

def test_history_roundtrip():
    game=chess.pgn.read_game(io.StringIO("1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 1-0"))
    records=extract_game_records(game,2)
    board=game.board()
    for rec,move in zip(records,game.mainline_moves()):
        for version in ("lc0","v2"):
            np.testing.assert_array_equal(decode_record(rec,version)["planes"],encode_board(board,version))
        board.push(move)

def test_four_models():
    for version in ("lc0","v2"):
        for kernel in ("standard","krb"):
            model=ChessNet(version=version,channels=96,blocks=6,backbone="mobilenet",kernel=kernel,head="wdlp")
            p,v=model(torch.randn(2,model.input_channels,8,8))
            assert p.shape==(2,4672) and v.wdl_logits.shape==(2,3) and v.plies_left.shape==(2,)
            (p.mean()+v.wdl_logits.mean()+v.plies_left.mean()).backward()
            assert len(model.trunk)==6
            for layer in model.modules():
                if isinstance(layer,ChessDepthwise):
                    assert layer.weight.grad is not None
                    assert layer.indices.shape==(576,9)
