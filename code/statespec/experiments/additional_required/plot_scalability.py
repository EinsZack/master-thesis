import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULT_CSV = Path("experiments/additional_required/results/scalability.csv")
FIG_DIR = Path("experiments/additional_required/figures")

METHODS = ["vanilla_sd", "goodspeed", "statespec"]
METHOD_LABELS = {
    "vanilla_sd": "Static Chain",
    "goodspeed": "GoodSpeed",
    "statespec": "StateSpec",
}
METHOD_COLORS = {
    "vanilla_sd": "#64748b",
    "goodspeed": "#f97316",
    "statespec": "#2563eb",
}

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "axes.spines.top": False,
    "axes.spines.right": False,
}
FIGSIZE = (7.2, 3.8)
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 11
LINE_WIDTH = 1.8
MARKER_SIZE = 5.5
BAND_ALPHA = 0.14


def read_rows(path: Path = RESULT_CSV) -> List[Dict[str, float]]:
    rows = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            parsed = {"method": row["method"]}
            for key, value in row.items():
                if key == "method":
                    continue
                parsed[key] = float(value)
            rows.append(parsed)
    return rows


def plot_line_with_band(ax, x, y, y_std, *, color: str, label: str) -> None:
    x_arr = np.array(x, dtype=float)
    y_arr = np.array(y, dtype=float)
    std_arr = np.array(y_std, dtype=float)
    ax.plot(
        x_arr,
        y_arr,
        marker="o",
        lw=LINE_WIDTH,
        ms=MARKER_SIZE,
        color=color,
        label=label,
    )
    ax.fill_between(
        x_arr,
        y_arr - std_arr,
        y_arr + std_arr,
        color=color,
        alpha=BAND_ALPHA,
        linewidth=0,
    )


def plot_scalability(rows: List[Dict[str, float]]) -> None:
    plt.rcParams.update({"font.size": TICK_SIZE, **PLOT_STYLE})
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for method in METHODS:
        method_rows = sorted(
            [row for row in rows if row["method"] == method],
            key=lambda row: row["num_devices"],
        )
        if not method_rows:
            continue
        plot_line_with_band(
            ax,
            [row["num_devices"] for row in method_rows],
            [row["goodput"] for row in method_rows],
            [row["goodput_std"] for row in method_rows],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )

    ax.set_xlabel("Number of draft devices", fontsize=LABEL_SIZE)
    ax.set_ylabel("Goodput (accepted tokens/s)", fontsize=LABEL_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=LEGEND_SIZE)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "scalability_goodput.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "scalability_goodput.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_scalability(read_rows())
    print(
        {
            "png": str(FIG_DIR / "scalability_goodput.png"),
            "pdf": str(FIG_DIR / "scalability_goodput.pdf"),
        }
    )


if __name__ == "__main__":
    main()
