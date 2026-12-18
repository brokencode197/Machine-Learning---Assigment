"""Convenience CLI entry point for preprocessing KingBase/Lichess PGNs."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chessnet.data.preprocess import main

if __name__ == "__main__":
    main()
