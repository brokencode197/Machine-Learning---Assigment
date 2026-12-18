# ChessNet MobileNet experiment

M1: 112 planes + standard 3x3; M2: 51 planes + standard 3x3;
M3: 112 planes + KRB 5x5; M4: 51 planes + KRB 5x5.
All use six blocks, 96 channels, expansion 6, SE and WDLP.
FX omits is960. The legacy fx52 encoder remains for compatibility only.
Lc0-style encoding is not verified against official C++ bit-for-bit.
KRB uses nine trainable weights scattered into a dense 5x5 kernel; no custom CUDA.
Policy head: 3x3 conv, BN, ReLU, 1x1 conv to 73 channels; square-major flatten to 4672.
WDLP: loss/draw/win logits and nonnegative normalized plies. Targets are min(plies/100,2).
Loss: policy CE + 0.01 WDL CE + 0.01 plies MSE (configurable experimental defaults, not claimed paper reproduction).
AdamW, plateau scheduler, gradient clipping, optional CUDA AMP, best/latest checkpoints, resume, early stopping.
Training policy CE is unmasked; inference masks illegal moves.

```bash
pip install -r requirements.txt
python scripts/preprocess.py --pgn-dir /path/to/pgn --out-dir data/experiment_30k --max-games 30000 --seed 42
python scripts/train.py --model m1 --data-dir data/experiment_30k --max-batches 2 --checkpoint checkpoints/smoke.pt
for model in m1 m2 m3 m4; do
  python scripts/train.py --model "$model" --data-dir data/experiment_30k --epochs 10 --batch-size 64 --seed 42
done
```

Add --amp on CUDA if desired. Add --evaluate-test only for final evaluation after tuning.
Resume with --resume checkpoints/m1_seed42.pt --epochs 20 and otherwise identical settings.
The 965-byte dataset from the previous MobileNet release is compatible; older datasets without history need reprocessing.
Use identical data, seeds and training budget across models; set --patience 0 to disable early stopping.
Update existing Git repository by extracting this ZIP to a temporary folder and running rsync -av --exclude=.git /tmp/chessnet-update/ChessNet/ ./ from the repository root. Review git diff before committing.
Tests: 23 passed, 3 skipped; CPU synthetic smoke training for all four variants. No full training benchmark.
