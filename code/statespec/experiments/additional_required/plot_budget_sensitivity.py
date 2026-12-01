import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULT_CSV = Path("experiments/additional_required/results/budget_sensitivity.csv")
FIG_DIR = Path("experiments/additional_required/figures")

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "axes.spines.top": False,
    "axes.spines.right": False,
}
FIGSIZE = (7.2, 3.8)
TITLE_SIZE = 16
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


def plot_budget_sensitivity(rows: List[Dict[str, float]]) -> None:
    plt.rcParams.update({"font.size": TICK_SIZE, **PLOT_STYLE})
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    state_rows = sorted(
        [row for row in rows if row["method"] == "statespec"],
        key=lambda row: row["budget"],
    )
    if not state_rows:
        raise RuntimeError(f"No StateSpec rows found in {RESULT_CSV}")

    x = np.array([row["budget"] for row in state_rows], dtype=float)
    goodput = np.array([row["goodput"] for row in state_rows], dtype=float)
    goodput_std = np.array([row["goodput_std"] for row in state_rows], dtype=float)
    latency = np.array([row["avg_round_latency"] for row in state_rows], dtype=float)
    latency_std = np.array([row["avg_round_latency_std"] for row in state_rows], dtype=float)

    fig, ax1 = plt.subplots(figsize=FIGSIZE)
    ax2 = ax1.twinx()

    ax1.plot(
        x,
        goodput,
        marker="o",
        lw=LINE_WIDTH,
        ms=MARKER_SIZE,
        color="#2563eb",
        label="Goodput",
    )
    ax1.fill_between(
        x,
        goodput - goodput_std,
        goodput + goodput_std,
        color="#2563eb",
        alpha=BAND_ALPHA,
        linewidth=0,
    )

    ax2.plot(
        x,
        latency,
        marker="s",
        lw=LINE_WIDTH,
        ms=MARKER_SIZE,
        color="#dc2626",
        label="Round latency",
    )
    ax2.fill_between(
        x,
        latency - latency_std,
        latency + latency_std,
        color="#dc2626",
        alpha=BAND_ALPHA,
        linewidth=0,
    )

    ax1.set_xlabel("Verification budget", fontsize=LABEL_SIZE)
    ax1.set_ylabel("Goodput (accepted tokens/s)", color="#2563eb", fontsize=LABEL_SIZE)
    ax2.set_ylabel("Round latency (s)", color="#dc2626", fontsize=LABEL_SIZE)
    ax1.tick_params(labelsize=TICK_SIZE)
    ax2.tick_params(labelsize=TICK_SIZE)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(
        lines,
        [line.get_label() for line in lines],
        frameon=False,
        loc="upper left",
        fontsize=LEGEND_SIZE,
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "budget_sensitivity.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "budget_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_budget_sensitivity(read_rows())
    print(
        {
            "png": str(FIG_DIR / "budget_sensitivity.png"),
            "pdf": str(FIG_DIR / "budget_sensitivity.pdf"),
        }
    )


if __name__ == "__main__":
    main()
