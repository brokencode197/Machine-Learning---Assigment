# ChessNet

ChessNet trains four MobileNet-style chess models on positions extracted from PGN games. The experiment compares two board representations and two depthwise kernels using the same dataset, legal-move policy targets, and win/draw/loss and remaining-plies targets. A local Flask board lets you play against a trained checkpoint on CPU.

| Model config | Board representation | Depthwise kernel |
| --- | --- | --- |
| [M1](config/m1.yaml) | Lc0-style history, 112 planes | Standard 3×3 |
| [M2](config/m2.yaml) | FX v2, 51 planes | Standard 3×3 |
| [M3](config/m3.yaml) | Lc0-style history, 112 planes | Knight–rook–bishop (KRB) 5×5 |
| [M4](config/m4.yaml) | FX v2, 51 planes | Knight–rook–bishop (KRB) 5×5 |

All four configurations use six blocks, 96 trunk channels, expansion factor 6, squeeze-and-excitation, and WDLP heads. FX v2 drops the Chess960 indicator for standard chess. The policy head emits 4,672 logits and uses a legal-move mask during training and evaluation. The default supervised loss is `0.988 × masked policy cross-entropy + 0.010 × WDL cross-entropy + 0.002 × plies MSE`. The plies target is capped at 200 half-moves and divided by 100.

## Install

Use Python 3.10 or newer. From the repo root, install the training and web UI dependencies.

```bash
python -m pip install -r requirements.txt
```

## Prepare a dataset

Put the KingBase PGN files in `datasets/raw/kingbase/`. The pipeline filters games, samples across ECO files, and deduplicates by move sequence before assigning each game to a single train, validation, or test split. All four models read the same memory-mapped NPY shards.

```bash
python scripts/preprocess.py \
  --pgn-dir datasets/raw/kingbase \
  --out-dir datasets/processed/smoke_500 \
  --max-games 500 \
  --seed 42
```

If that dataset already exists, use it directly or choose a fresh output directory. To prepare data for the report's KingBase 200k experiment, use `--max-games 200000 --compact-board` and set `--out-dir datasets/processed/kingbase_200k`. See the [preprocessing guide](src/chessnet/data/README.md) for filtering, opening skips, and sampling options.

For smaller datasets on disk, add `--game-order` to store each board once and reconstruct Lc0 history on read. Add `--compact-board` to pack each board into 4 bits per square and enable game-ordered storage. Both modes require `--sample-rate 1 --skip-opening-plies 0`.

## Train and inspect a run

The YAML selects the architecture. Training parameters and paths are passed on the command line. Run a quick CPU check with two batches per split used by training.

```bash
python scripts/train.py \
  --config-model config/m1.yaml \
  --data-dir datasets/processed/smoke_500 \
  --dir-output checkpoints/m1_smoke_500 \
  --device cpu --num-workers 0 \
  --epochs 1 --batch-size 4 --max-batches 2
```

For a full run, omit `--max-batches` and set the desired epoch count and batch size. The trainer defaults to 10 epochs and batch size 256. Use a separate output directory for each model and seed. Use `--device cuda --amp` for CUDA mixed precision.

The trainer writes these files in `--dir-output` after each validation:

| File | Contents |
| --- | --- |
| `latest.pt` | Most recent validation checkpoint with training state |
| `best.pt` | Checkpoint with the lowest validation loss |
| `model_config.yaml` | Architecture used for the run |
| `metrics.json`, `metrics.csv` | Train and validation metrics, including policy top-1 and top-5 |
| `loss.png` | Train and validation loss plot |
| `train_loss.json`, `train_loss.csv` | More frequent training loss measurements when `--loss-per-epoch` is set |

By default, validation runs at the end of each epoch. Use `--validate-per-epoch` for more frequent validation and checkpoint saves. To continue a run, keep the same configuration and data paths, use `--resume <dir-output>/latest.pt`, and set `--epochs` to the target total. The current resume logic starts at the next epoch, so a checkpoint saved mid-epoch resumes after that epoch. Use `--evaluate-test` for a final evaluation with `best.pt`. See the [training CLI guide](scripts/README.md) for all options.

## Play against a checkpoint

Start the Flask server on CPU from the repo root. Point `--checkpoint` to the checkpoint you want to play against.

```bash
python scripts/play.py --checkpoint checkpoints/m1_smoke_500/best.pt
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Choose **Trắng** (White) or **Đen** (Black), then press **Chơi** (Play). Drag a piece to a highlighted square or click a piece and its destination. The move panel records both sides in algebraic notation. The board prompts for a promotion piece when needed. ChessNet replies with its highest-scoring legal move from the policy head.

The UI also accepts an existing supervised checkpoint such as `checkpoints/smoke.best.pt`. If Flask is already installed in `.venv-preprocess`, use `.venv-preprocess/bin/python` to launch it. Use `--port 8766` if the default port is in use, then open the matching localhost URL.

## Report

The [LaTeX report](report/bao-cao-chessnet.tex) includes reproduction instructions in its appendix. With a TeX installation that includes `vntex`, run the following from the repository root.

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error bao-cao-chessnet.tex
```

The PDF is generated at `report/bao-cao-chessnet.pdf`.

## References

- [Representation Matters for Mastering Chess](2304.14918v2.pdf) for FX inputs and WDLP.
- [Optimized Kernels in MobileNet Architectures for Computer Chess](Mobilenet_BRK_Chess_ICGA.pdf) for the KRB kernel.
