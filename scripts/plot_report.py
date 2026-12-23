"""Rebuild the figures in report/graphics from the ChessNet experiment logs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report" / "graphics"
MODELS = ("M1", "M2", "M3", "M4")
COLORS = dict(zip(MODELS, ("#235A50", "#2F6E9E", "#A05019", "#784484"), strict=True))
MARKERS = dict(zip(MODELS, ("o", "s", "^", "D"), strict=True))


def checkpoint_directory(model):
    folder = ROOT / "checkpoints" / f"{model.lower()}_kingbase200k"
    return folder if (folder / "test.json").is_file() else folder / folder.name


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, digits=2, signed=False):
    return format(value, f"{'+' if signed else ''}.{digits}f").replace("-", "−").replace(".", ",")


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#BFC9CA")
    axis.tick_params(color="#BFC9CA")
    axis.grid(axis="y", color="#E3E9E9", linewidth=0.65)
    axis.set_axisbelow(True)


def save(figure, filename):
    figure.savefig(OUTPUT / filename, metadata={"CreationDate": None})
    plt.close(figure)


def plot_test_differences(tests):
    comparisons = (
        ("FX với kernel chuẩn", "M1", "M2"),
        ("FX với kernel KRB", "M3", "M4"),
        ("KRB với Lc0", "M1", "M3"),
        ("KRB với FX", "M2", "M4"),
    )
    names = [f"{label}\n{start} → {end}" for label, start, end in comparisons]
    colors = ["#2F6E9E", "#2F6E9E", "#A05019", "#A05019"]
    figure, axes = plt.subplots(1, 2, figsize=(6.25, 2.65), sharey=True, layout="constrained")

    for axis, key, title in zip(
        axes, ("policy_accuracy", "wdl_accuracy"), ("Policy Top-1", "WDL accuracy"), strict=True
    ):
        delta = [100 * (tests[end][key] - tests[start][key]) for _, start, end in comparisons]
        axis.barh(range(len(names)), delta, color=colors, height=0.56, alpha=0.86)
        axis.axvline(0, color="#5F7074", linewidth=0.8)
        axis.set(yticks=range(len(names)), yticklabels=names, title=title, xlim=(-0.63, 1.97))
        axis.set_xlabel("Chênh lệch (điểm phần trăm)")
        axis.set_xticks((-0.5, 0, 0.5, 1.0, 1.5))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 1)))
        for row, value in enumerate(delta):
            offset = 0.045 if value >= 0 else -0.045
            axis.text(
                value + offset, row, number(value, signed=True),
                ha="left" if value >= 0 else "right", va="center", fontsize=8,
            )
        style_axis(axis)
        axis.grid(False, axis="y")
        axis.grid(True, axis="x", color="#E3E9E9", linewidth=0.65)
        axis.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    save(figure, "chenh-lech-du-doan.pdf")


def plot_validation(histories):
    figure, axes = plt.subplots(1, 2, figsize=(6.25, 2.6), layout="constrained")
    for axis, key, title, ylabel, scale in (
        (axes[0], "validation_loss", "Validation loss", "Loss", 1),
        (axes[1], "validation_policy_accuracy", "Policy Top-1 trên validation", "Top-1 (%)", 100),
    ):
        for model, rows in histories.items():
            steps = [int(row["step"]) / 1000 for row in rows]
            values = [float(row[key]) * scale for row in rows]
            axis.plot(
                steps, values, color=COLORS[model], marker=MARKERS[model],
                markersize=3.0, markevery=6, linewidth=1.25, label=model,
            )
        axis.set(title=title, xlabel="Bước cập nhật (nghìn)", ylabel=ylabel)
        axis.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 1)))
        style_axis(axis)
    axes[1].legend(loc="lower right", ncols=2, frameon=False, handlelength=1.6)
    save(figure, "validation-m1-m4.pdf")


def plot_gpu_tradeoffs(tests, benchmark):
    footprints = {row["model_name"].split()[0]: row for row in benchmark["model_footprints"]}
    throughput = {
        row["model_name"].split()[0]: row["positions_per_sec"]
        for row in benchmark["m1_m4_architecture_latency"]
        if row["device"] == "cuda" and row["precision"] == "fp32" and row["batch_size"] == 64
    }

    figure, axes = plt.subplots(1, 2, figsize=(6.25, 2.55), layout="constrained")
    for axis, x, key, xlabel, ylabel in (
        (
            axes[0], {m: footprints[m]["executed_flops"] / 1_000_000 for m in MODELS},
            "policy_accuracy", "FLOPs ước tính (triệu)", "Policy Top-1 (%)",
        ),
        (axes[1], throughput, "wdl_accuracy", "Thông lượng GPU (thế/s)", "WDL accuracy (%)"),
    ):
        for model in MODELS:
            y = 100 * tests[model][key]
            axis.scatter(x[model], y, color=COLORS[model], marker=MARKERS[model], s=37, zorder=3)
            offset = (-6, 5) if x[model] == max(x.values()) else (6, 5)
            axis.annotate(
                model, (x[model], y), xytext=offset, textcoords="offset points",
                ha="right" if offset[0] < 0 else "left", color=COLORS[model], weight="bold",
            )
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.margins(x=0.13, y=0.22)
        axis.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        axis.yaxis.set_major_locator(MaxNLocator(5))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, 1)))
        style_axis(axis)
    save(figure, "danh-doi-gpu.pdf")


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.labelcolor": "#23363B",
        "text.color": "#23363B",
        "xtick.color": "#374C53",
        "ytick.color": "#374C53",
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
    })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tests, histories = {}, {}
    for model in MODELS:
        folder = checkpoint_directory(model)
        tests[model] = read_json(folder / "test.json")["metrics"]
        with (folder / "metrics.csv").open(encoding="utf-8", newline="") as handle:
            histories[model] = sorted(csv.DictReader(handle), key=lambda row: int(row["step"]))

    benchmark = read_json(ROOT / "results" / "benchmark_full" / "benchmark_summary.json")
    plot_test_differences(tests)
    plot_validation(histories)
    plot_gpu_tradeoffs(tests, benchmark)


if __name__ == "__main__":
    main()
