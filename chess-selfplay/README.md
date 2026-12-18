# KataGo-Style Chess Self-Play & Training Framework

High-throughput C++17 (`pybind11` + OpenMP) Bitboard/MCTS self-play engine paired with PyTorch batched GPU inference, Ping-Pong Double Buffering, and KataGo RL training mechanisms.

## Features
- **Zero-Copy C++ <-> PyTorch Interface:** Pinned host memory + NumPy buffer views (`select_batch`, `expand_and_backup_batch`, `pop_completed_samples`) with zero `libtorch` C++ ABI dependency.
- **Flat-Arena MCTS (`cpp/mcts_engine.cpp`):** Compact 36-byte `MCTSNode` stored in per-game pre-reserved `std::vector` arenas with BFS subtree compaction on move commit and full 8-ply move history tracking.
- **Full KataGo Self-Play Stack:**
  - Playout Cap Randomization (PCR) with tree-reuse visit safety.
  - Root Dirichlet noise (Full Search only).
  - Forced Playouts & Policy Target Pruning (Full Search only).
  - First Play Urgency (FPU) reduction.
  - Auxiliary training targets: `outcome_z`, 3-class `wdl_target`, sparse `pi`, and opponent `next_pi` (`has_next_pi`).
- **Hot-Swappable Architecture:** Only [`cpp/codec.hpp`](cpp/codec.hpp) and [`python/model_adapter.py`](python/model_adapter.py) encode boards/moves and model inference/loss. Default `codec.hpp` matches `src/chessnet/encoding/` V2 (51 `float32` planes, 4672 AlphaZero actions) 1-to-1.
- **Ping-Pong Double Buffering (`python/self_play.py`):** 2 independent C++ engines overlap CPU MCTS tree operations with async CUDA inference streams and events.
- **Automatic Mixed Precision (`python/train.py`):** Auto-selects `bfloat16` (RTX 30xx/40xx, L4, A100) or `float16 + GradScaler` (T4).

## Quickstart (Fedora / Linux)
```bash
cd chess-selfplay
bash scripts/setup_fedora.sh
source .venv/bin/activate
python scripts/benchmark_nps.py
python python/train.py --adapter dummy_resnet --resume
```

## Quickstart (Google Colab)
Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab, mount Google Drive, run `bash scripts/setup_colab.sh`, and launch `python3 python/train.py --resume`.

## Swapping in Your Real Model
See [`ADAPTATION_GUIDE.md`](ADAPTATION_GUIDE.md) for the 4-step workflow.
