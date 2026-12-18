#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/5] Checking Fedora build dependencies..."
MISSING_PKGS=()
for pkg in gcc-c++ cmake python3-devel libgomp git curl; do
    if ! rpm -q "$pkg" >/dev/null 2>&1; then
        MISSING_PKGS+=("$pkg")
    fi
done

if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
    echo "Installing missing Fedora packages: ${MISSING_PKGS[*]}"
    sudo dnf install -y "${MISSING_PKGS[@]}"
else
    echo "All required Fedora system packages are already installed."
fi

echo "[2/5] Fetching disservin/chess-library (chess.hpp)..."
mkdir -p cpp/third_party
if [ ! -f cpp/third_party/chess.hpp ]; then
    curl -fSL https://raw.githubusercontent.com/Disservin/chess-library/master/include/chess.hpp \
        -o cpp/third_party/chess.hpp
fi

echo "[3/5] Setting up Python virtual environment (.venv)..."
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "[4/5] Compiling C++17 OpenMP MCTS extension (mcts_cpp)..."
python setup.py build_ext --inplace
python -c "import mcts_cpp; print('mcts_cpp ready:', mcts_cpp.get_num_planes(), mcts_cpp.get_action_size(), mcts_cpp.get_input_dtype())"

echo "[5/5] Running pytest verification..."
pytest tests/ -v
echo "Setup complete! Activate venv with: source .venv/bin/activate"
