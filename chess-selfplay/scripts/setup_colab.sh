#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Checking Ubuntu/Colab build tools..."
if ! command -v g++ >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y -qq g++ libgomp1 curl
fi

echo "[2/4] Fetching disservin/chess-library (chess.hpp)..."
mkdir -p cpp/third_party
if [ ! -f cpp/third_party/chess.hpp ]; then
    curl -fSL https://raw.githubusercontent.com/Disservin/chess-library/master/include/chess.hpp \
        -o cpp/third_party/chess.hpp
fi

echo "[3/4] Installing Python dependencies..."
pip install -q pybind11 pyyaml python-chess pytest

echo "[4/4] Compiling mcts_cpp for active Colab CPU (-march=native -fopenmp)..."
python3 setup.py build_ext --inplace
python3 -c "import mcts_cpp; print('mcts_cpp ready:', mcts_cpp.get_num_planes(), mcts_cpp.get_action_size(), mcts_cpp.get_input_dtype())"
