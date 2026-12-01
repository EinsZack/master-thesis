from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.plot_style import (
    configure_matplotlib,
    grouped_summary,
    read_jsonl,
    save_figure,
)
from common.result_io import write_csv, write_json

import matplotlib.pyplot as plt


ROOT = V3_ROOT / "fig7_scalability"
BASE_RAW = ROOT / "results" / "scalability_raw.jsonl"
EQUAL_TREE_RAW = (
    ROOT / "results" / "equal_tree_scalability_raw.jsonl"
)
OUTPUT_STEM = "fig7_scalability_heatmap_only_preview"
FIGURE_SIZE = (7.05, 2.3)
METHODS = [
    ("static_chain", "Static Chain"),
    ("goodspeed", "GoodSpeed"),
    ("equal_tree", "Equal-Budget\nTree"),
    ("statespec", "StateSpec"),
]


def summarize() -> list[dict]:
    rows = read_jsonl(BASE_RAW) + read_jsonl(EQUAL_TREE_RAW)
    rows = [
        row for row in rows if row["budget_regime"] == "proportional"
    ]
    summary = grouped_summary(
        rows,
        ["method", "budget_regime", "num_devices", "budget"],
        ["goodput", "avg_round_latency"],
    )
    return sorted(
        summary,
        key=lambda row: (row["method"], row["num_devices"]),
    )


def write_outputs(rows: list[dict]) -> None:
    write_csv(
        ROOT / "results" / f"{OUTPUT_STEM}_summary.csv",
        rows,
    )
    write_json(
        ROOT / "results" / f"{OUTPUT_STEM}_summary.json",
        {
            "experiment": OUTPUT_STEM,
            "budget_regime": "10 verification slots per active device",
            "ci": "95% normal confidence interval across five paired seeds",
            "base_data": str(BASE_RAW.relative_to(PROJECT_ROOT)),
            "extension_data": str(
                EQUAL_TREE_RAW.relative_to(PROJECT_ROOT)
            ),
            "rows": rows,
        },
    )


def plot(rows: list[dict]) -> None:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    counts = sorted({int(row["num_devices"]) for row in rows})
    matrix = np.array(
        [
            [
                next(
                    row["goodput"]
                    for row in rows
                    if row["method"] == method
                    and row["num_devices"] == count
                )
                for count in counts
            ]
            for method, _ in METHODS
        ]
    )
    image = ax.imshow(
        matrix,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=float(matrix.max()) * 1.03,
        aspect="auto",
    )
    ax.set_xlabel("Number of draft devices")
    ax.set_xticks(np.arange(len(counts)), counts)
    ax.set_yticks(
        np.arange(len(METHODS)),
        [label for _, label in METHODS],
    )
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=9.5)

    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            ax.text(
                col_idx,
                row_idx,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=9.0,
                color=(
                    "white"
                    if image.norm(value) > 0.52
                    else "#1f2937"
                ),
            )

    colorbar = fig.colorbar(image, ax=ax, pad=0.012, fraction=0.026)
    colorbar.set_label("Goodput (tokens/s)", fontsize=9.5, labelpad=4)
    colorbar.ax.tick_params(labelsize=8)

    fig.subplots_adjust(
        left=0.18,
        right=0.91,
        bottom=0.22,
        top=0.96,
    )
    save_figure(fig, ROOT / "figures", OUTPUT_STEM)


def main() -> None:
    rows = summarize()
    write_outputs(rows)
    plot(rows)
    print(ROOT / "figures" / f"{OUTPUT_STEM}.pdf")


if __name__ == "__main__":
    main()
