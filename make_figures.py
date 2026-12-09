"""Generate the paper, slide, and portfolio figures from common study evidence."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image

from model import ARCHITECTURES
from study import read_json


COLORS = {0: "#3b5264", 10: "#506ac6", 20: "#007b6e", 35: "#8560b1", 50: "#a65319", 65: "#a63c62"}
INK = "#172c3a"
GRID = "#dce6e5"


def configure_plots():
    """Use consistent type, axes, and grid contrast across the paper and slides."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
                         "axes.titleweight": "bold", "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#789198", "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "grid.color": GRID, "axes.axisbelow": True, "savefig.dpi": 210})


def save(fig, folder, name):
    """Save one sharp PNG and release its resources."""
    fig.savefig(folder / (name + ".png"), bbox_inches="tight", facecolor="white", pad_inches=0.12)
    plt.close(fig)


def run_groups(results, architecture):
    """Pair a rate with its available seed histories in ascending dropout order."""
    runs = [row for row in results["histories"] if row["architecture"] == architecture]
    return [(rate, [row for row in runs if row["drop_percent"] == rate])
            for rate in sorted({row["drop_percent"] for row in runs})]


def mean_curve(axis, runs, field, rate, label, dashed=False):
    """Draw the mean curve, shading the sample SD when multiple seeds are available."""
    values = np.array([[row[field] for row in run["epochs"]] for run in runs])
    x = np.arange(1, values.shape[1] + 1)
    center = values.mean(axis=0)
    color = COLORS[rate]
    axis.plot(x, center, color=color, lw=2.0, label=label, linestyle="--" if dashed else "-")
    if len(values) > 1 and not dashed:
        spread = values.std(axis=0, ddof=1)
        axis.fill_between(x, center - spread, center + spread, color=color, alpha=0.12)


def epoch_axes(axis, first=1):
    """Give all curve panels matching epoch ticks and a visible 12-epoch boundary."""
    axis.axvline(12, color="#646b70", linewidth=1, linestyle=":")
    axis.set(xlim=(first, 40), xlabel="Epoch", xticks=[x for x in (1, 5, 12, 20, 30, 40) if x >= first])
    axis.grid(axis="y")


def learning_curves(results, folder):
    """Compare validation-loss trajectories for all trained rates and all three models."""
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 8.0), layout="constrained")
    for axis, (arch, title) in zip(axes, ARCHITECTURES.items()):
        for rate, runs in run_groups(results, arch):
            mean_curve(axis, runs, "validation_loss", rate, f"{rate}%")
        epoch_axes(axis, first=5)
        axis.set(title=title, ylabel="Validation loss")
        if axis.lines and len(axis.lines) > 1:
            axis.legend(loc="upper right", frameon=False, ncol=3, fontsize=9)
    save(fig, folder, "learning_curves")


def focused_curves(results, folder):
    """Show the original MLP's evaluation-mode training and validation loss near epoch 12."""
    groups = dict(run_groups(results, "original"))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.25), layout="constrained", sharey=True)
    for axis, rate in zip(axes, (0, 50)):
        if rate in groups:
            mean_curve(axis, groups[rate], "validation_loss", rate, "Validation")
            mean_curve(axis, groups[rate], "train_loss", rate, "Training", dashed=True)
        epoch_axes(axis, first=5)
        axis.set_title(f"{rate}% dropout")
        axis.set_ylim(bottom=0)
        if rate in groups:
            axis.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("Cross-entropy")
    save(fig, folder, "original_curves")


def accuracy_comparison(results, folder):
    """Plot the official-test seed means and sample SD at both checkpoint horizons."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained", sharey=True)
    for axis, (arch, title) in zip(axes, ARCHITECTURES.items()):
        rates = [rate for rate, _ in run_groups(results, arch)]
        pairs = {(row["drop_percent"], row["horizon"]): row for row in results["summary"]
                 if row["architecture"] == arch}
        for horizon, offset, color, marker in ((12, -0.10, "#66788d", "o"), (40, 0.10, "#007b6e", "D")):
            rows = [pairs[rate, horizon] for rate in rates]
            means = [row["test_accuracy_mean"] for row in rows]
            deviations = [row["test_accuracy_sd"] or 0 for row in rows]
            axis.errorbar(np.arange(len(rates)) + offset, means, yerr=deviations,
                          color=color, fmt=marker, label=f"Through {horizon}", capsize=3)
        axis.set(xticks=np.arange(len(rates)), xticklabels=[f"{rate}%" for rate in rates],
                 title=title, xlabel="Dropout", xlim=(-0.45, max(0.55, len(rates) - 0.55)))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        axis.grid(axis="y")
    axes[0].set_ylabel("Official test accuracy")
    axes[-1].legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, folder, "test_accuracy")


def matrix_label(results, key):
    """Format an official prediction ID as an architecture and dropout label."""
    for row in results["runs"]:
        name = f"{row['architecture']}_drop{row['drop_percent']:02d}_seed{row['seed']}_h{row['horizon']}"
        if name == key:
            return f"{ARCHITECTURES[row['architecture']]}, {row['drop_percent']}%"
    return key


def confusion_comparison(results, evidence, folder):
    """Render the selected and reference confusion matrices with off-diagonal detail."""
    matrices = read_json(evidence / "confusion.json")
    keys = [results["errors"]["reference"], results["errors"]["demo"]]
    counts = [np.array(matrices[key]) for key in keys]
    errors = [matrix.copy() for matrix in counts]
    for matrix in errors:
        np.fill_diagonal(matrix, 0)
    cap = max(1, *(matrix.max() for matrix in errors))
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.25), layout="constrained")
    for axis, matrix, originals, key in zip(axes, errors, counts, keys):
        axis.imshow(matrix, cmap="GnBu", vmin=0, vmax=cap)
        for y in range(10):
            for x in range(10):
                effective = matrix[y, x]
                if y == x:
                    axis.text(x, y, str(originals[y, x]), ha="center", va="center", fontsize=7, color="#536975")
                elif effective:
                    axis.text(x, y, str(effective), ha="center", va="center", fontsize=8,
                              color="white" if effective > cap * 0.6 else INK)
        axis.set(title=matrix_label(results, key), xlabel="Predicted digit", ylabel="True digit",
                 xticks=range(10), yticks=range(10))
    save(fig, folder, "confusion")


def example_grid(results, evidence, folder):
    """Show the first two official test examples in each predefined disagreement group."""
    examples = results["errors"]["images"]
    fig, axes = plt.subplots(1, 6, figsize=(10.2, 2.35), layout="constrained")
    for letter, category in enumerate(("corrected", "introduced", "both_wrong")):
        cases = [example for example in examples if example["category"] == category][:2]
        for index, axis in enumerate(axes[letter * 2:letter * 2 + 2]):
            axis.set_axis_off()
            if index >= len(cases):
                continue
            case = cases[index]
            with Image.open(evidence / "examples" / case["image"]) as image:
                axis.imshow(np.asarray(image), cmap="gray", interpolation="nearest", vmin=0, vmax=255)
            axis.set_title(category.replace("_", " ").capitalize() + f" #{case['test_index']}",
                           fontsize=9, pad=7)
            axis.text(0.5, -0.10, f"True {case['true']}  |  {case['reference']} → {case['demo']}",
                      transform=axis.transAxes, ha="center", va="top", fontsize=8)
    save(fig, folder, "mistakes")


def main():
    """Build all figures from the same evidence archive that powers the dashboard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    evidence = args.evidence
    folder = evidence / "figures"
    folder.mkdir(exist_ok=True)
    results = read_json(evidence / "results.json")
    configure_plots()
    learning_curves(results, folder)
    focused_curves(results, folder)
    accuracy_comparison(results, folder)
    confusion_comparison(results, evidence, folder)
    example_grid(results, evidence, folder)


if __name__ == "__main__":
    main()
