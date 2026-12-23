"""Print the LaTeX data rows for the report's WDL table."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="Dataset metadata.json")
    args = parser.parse_args()
    splits = json.loads(args.metadata.read_text(encoding="utf-8"))["stats"]["splits"]
    rows = [(label, splits[key]) for key, label in (
        ("train", "Train"), ("val", "Validation"), ("test", "Test"),
    )]
    wdl_keys = ("wdl_loss", "wdl_draw", "wdl_win")
    total = {
        key: sum(stats[key] for _, stats in rows)
        for key in ("games", "positions", *wdl_keys)
    }

    for label, stats in [*rows, ("Tổng", total)]:
        counts = [r"\(" + f"{stats[key]:,}".replace(",", r"\,") + r"\)"
                  for key in ("games", "positions")]
        rates = [
            r"\pct{" + f"{100 * stats[key] / stats['positions']:.2f}".replace(".", ",") + "}"
            for key in wdl_keys
        ] if stats["positions"] else ["--"] * len(wdl_keys)
        print(" & ".join([label, *counts, *rates]) + r" \\")


if __name__ == "__main__":
    main()
