# ChessNet MobileNet experiment

M1: 112 planes (`lc0`) + standard 3x3; M2: 51 planes (`v2`) + standard 3x3;
M3: 112 planes (`lc0`) + KRB 5x5; M4: 51 planes (`v2`) + KRB 5x5.
All use six blocks, 96 channels, expansion 6, SE and WDLP.
FX (`v2`) omits `is960`. The legacy `fx52` and `v1` encoders remain for compatibility only.
Lc0 (`lc0`) follows the official `INPUT_CLASSICAL_112_PLANE` layout (`lc0/src/neural/encoder.cc`): 8 history timesteps × (6 P1 + 6 P2 + 1 repetition) + castling `[P1-Q, P1-K, P2-Q, P2-K]` + `black_to_move` + `rule50/100` + `unused(0)` + `all_ones(1)`.
KRB uses nine trainable weights scattered into a dense 5x5 kernel; no custom CUDA.
Policy head: 3x3 conv, BN, ReLU, 1x1 conv to 73 channels; square-major flatten to 4672 (`square_index * 73 + move_plane`), verified compatible with `policy_map.py`.
WDLP: loss/draw/win logits (`0=Loss, 1=Draw, 2=Win`) and nonnegative normalized plies (`min(plies_left / 100, 2.0)`).
The supervised trainer uses 0.988 × legal-masked policy CE + 0.010 × WDL CE + 0.002 × plies MSE.
AdamW, plateau scheduler, gradient clipping, optional CUDA AMP, best/latest checkpoints, resume, early stopping.

---

## Data Pipeline (aligned with `README_DATA.md`)

- **Filtering:** Standard classical games only (`--min-elo 2200`, `--min-plies 10`, rejects rapid/blitz/bullet/fast events & `TimeControl < 1500s`, Chess960/variants, custom `FEN`, invalid results and PGN parse errors).
- **Sampling & Deduplication:** Seeded **Reservoir Sampling** balanced across all ECO PGN files (`--sampling reservoir`) + canonical UCI move-sequence **game deduplication** before strict game-level `train / val / test` splitting.
- **Unified NPY Shards (`np.load(..., mmap_mode="r")`):** Single preprocessed directory serves all 4 models (`m1–m4`) with identical sample IDs, splits, labels, and CSR legal move masks:
  ```text
  datasets/processed/<name>/
  ├── metadata.json
  ├── train/  (shard_XXXX_records.npy [806B], shard_XXXX_legal_indices.npy [uint16], shard_XXXX_legal_offsets.npy [uint32])
  ├── val/
  └── test/
  ```
- **Dataset Output Contract (`ChessDataset`):**
  - `planes`: `float16` `(112, 8, 8)` (`lc0`) or `(51, 8, 8)` (`v2`) *(pass `dtype=torch.float32` if full precision is desired)*
  - `policy`: `int64` scalar in `[0, 4671]`
  - `wdl`: `int64` scalar in `{0=Loss, 1=Draw, 2=Win}`
  - `value`: `float16` scalar in `{-1.0, 0.0, +1.0}`
  - `plies_left`: `float16` scalar (`min(raw / 100.0, 2.0)`)
  - `legal_mask`: `bool` `(4672,)` (`True` = legal move; `policy` always legal)

### Quickstart Commands

```bash
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .

# 1. Smoke dataset (500 classical games, reservoir sampled across all 15 KingBase ECO files)
python scripts/preprocess.py --pgn-dir datasets/raw/kingbase --out-dir datasets/processed/smoke_500 --max-games 500 --min-elo 2200 --seed 42 --shard-size 8192

# 2. Full experiment dataset (30,000 classical games ≈ 2.46M positions, ~2.04 GB, ~15 min)
python scripts/preprocess.py --pgn-dir datasets/raw/kingbase --out-dir datasets/processed/experiment_30k --max-games 30000 --min-elo 2200 --seed 42 --shard-size 65536

# 3. Smoke training & full runs
python scripts/train.py --model m1 --data-dir datasets/processed/smoke_500 --epochs 1 --batch-size 4 --max-batches 2 --checkpoint checkpoints/smoke.pt
for model in m1 m2 m3 m4; do
  python scripts/train.py --config "config/${model}.yaml" --data-dir datasets/processed/experiment_30k
done
```

For a GPU pilot on the processed experiment dataset, run
`python scripts/train.py --config config/m3.yaml --device cuda --amp --epochs 1 --max-batches 8 --checkpoint checkpoints/pilot/m3.pt`.
After each epoch, the trainer exports `.metrics.json`, `.metrics.csv`, and `.loss.png` next to the checkpoint.
The two metrics files include train and validation losses, positions per second, and peak allocated GPU memory (MiB) when using CUDA. The plot shows total train and validation loss by epoch. Resume restores the epoch history from the checkpoint.
Fresh preprocessing runs use a new output directory. Resume checks the dataset metadata and policy objective recorded in the checkpoint.

Add `--amp` on CUDA if desired. Add `--evaluate-test` only for final evaluation after tuning.
Resume with `--resume checkpoints/m1_seed42.pt --epochs 20` and otherwise identical settings.
Use identical data, seeds and training budget across models; set `--patience 0` to disable early stopping.

### Optional game-ordered storage

Add `--game-order` during preprocessing to store each position once (`135 B` record + `~65 B` CSR legal mask ≈ **`~200 B/position`** → only **~470 MB** for 30,000 games, or **~16.5 GB** for all 1.08M classical KingBase games) and reconstruct Lc0 history on read. Each shard holds whole games. Training still shuffles sample indices. This mode supports `--sample-rate 1 --skip-opening-plies 0`; the reader detects the format from metadata. Point the usual train command at the new directory with `--data-dir`. Old datasets remain readable.

### Measured Benchmarks (`datasets/processed/smoke_500`, Windows laptop CPU)

- **KingBase Lite 2019 full scan (15 ECO files):** `1,150,770` games scanned → `72,955` non-classical (rapid/blitz/bullet) skipped → `1,077,685` eligible classical games (`56s` total for 500-game reservoir run).
- **Storage footprint:** `41,066` positions in `34.1 MB` (**~871 B/position** including Lc0 112 history + FX 51 + CSR legal move masks; ~2.04 GB projected for 30,000 games).
- **DataLoader throughput (`batch_size=256`, `num_workers=0`, `float16` + `legal_mask`):**
  - `lc0` `(112, 8, 8)`: **6,435 pos/s**
  - `v2` `(51, 8, 8)`: **4,712 pos/s**
- **Tests:** `pytest -v` → **31 passed** (covers Lc0 112, FX 51, policy flatten parity, legal mask, classical filter, deduplication, NPY mmap shards, sample ID alignment, and forward/backward on all 4 models `m1–m4`).
