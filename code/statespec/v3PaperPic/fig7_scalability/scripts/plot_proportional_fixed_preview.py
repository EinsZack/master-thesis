from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.plot_style import (
    DOUBLE_COLUMN,
    configure_matplotlib,
    grouped_summary,
    read_jsonl,
    save_figure,
)
from common.result_io import write_csv, write_json

import matplotlib.pyplot as plt


ROOT = V3_ROOT / "fig7_scalability"
BASE_RAW = ROOT / "results" / "scalability_raw.jsonl"
EQUAL_TREE_FIXED_RAW = (
    ROOT / "results" / "equal_tree_scalability_fixed_raw.jsonl"
)
METHODS = [
    ("static_chain", "Static Chain"),
    ("goodspeed", "GoodSpeed"),
    ("equal_tree", "Equal-Budget\nTree"),
    ("statespec", "StateSpec"),
]
OUTPUT_STEM = "fig7_scalability_proportional_fixed_preview"


def summarize() -> list[dict]:
    rows = read_jsonl(BASE_RAW) + read_jsonl(EQUAL_TREE_FIXED_RAW)
    summary = grouped_summary(
        rows,
        ["method", "budget_regime", "num_devices", "budget"],
        ["goodput", "avg_round_latency"],
    )
    return sorted(
        summary,
        key=lambda row: (
            row["method"],
            row["budget_regime"],
            row["num_devices"],
        ),
    )


def write_outputs(rows: list[dict]) -> None:
    output_rows = [
        row
        for row in rows
        if row["budget_regime"] == "fixed"
        or (
            row["method"] == "statespec"
            and row["budget_regime"] == "proportional"
        )
    ]
    write_csv(
        ROOT / "results" / f"{OUTPUT_STEM}_summary.csv",
        output_rows,
    )
    write_json(
        ROOT / "results" / f"{OUTPUT_STEM}_summary.json",
        {
            "experiment": OUTPUT_STEM,
            "ci": "95% normal confidence interval across five paired seeds",
            "left_panel": "StateSpec with 10 verification slots per active device",
            "right_panel": "cross-method goodput with fixed total verification budget 40",
            "base_data": str(BASE_RAW.relative_to(PROJECT_ROOT)),
            "extension_data": str(
                EQUAL_TREE_FIXED_RAW.relative_to(PROJECT_ROOT)
            ),
            "rows": output_rows,
        },
    )


def plot(rows: list[dict]) -> None:
    configure_matplotlib()
    fig, (ax_bars, ax_heatmap) = plt.subplots(
        1,
        2,
        figsize=DOUBLE_COLUMN,
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    state_rows = [row for row in rows if row["method"] == "statespec"]
    counts = sorted({int(row["num_devices"]) for row in state_rows})
    proportional = [
        next(
            row["goodput"]
            for row in state_rows
            if row["budget_regime"] == "proportional"
            and row["num_devices"] == count
        )
        for count in counts
    ]
    proportional_ci = [
        next(
            row["goodput_ci95"]
            for row in state_rows
            if row["budget_regime"] == "proportional"
            and row["num_devices"] == count
        )
        for count in counts
    ]
    x = np.arange(len(counts))
    ax_bars.bar(
        x,
        proportional,
        0.62,
        yerr=proportional_ci,
        capsize=2,
        color="#1f5a99",
        error_kw={"elinewidth": 0.7, "capthick": 0.7},
    )
    ax_bars.set_xlabel("Number of draft devices")
    ax_bars.set_ylabel("StateSpec goodput (tokens/s)")
    ax_bars.set_xticks(x, [str(count) for count in counts])
    ax_bars.tick_params(axis="x", labelsize=10)
    ax_bars.grid(axis="y")
    ax_bars.text(
        0.02,
        0.96,
        "Proportional budget = 10/device",
        transform=ax_bars.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    matrix = np.array(
        [
            [
                next(
                    row["goodput"]
                    for row in rows
                    if row["method"] == method
                    and row["budget_regime"] == "fixed"
                    and row["num_devices"] == count
                )
                for count in counts
            ]
            for method, _ in METHODS
        ]
    )
    image = ax_heatmap.imshow(
        matrix,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=float(matrix.max()) * 1.03,
        aspect="auto",
    )
    ax_heatmap.set_xlabel("Number of draft devices")
    ax_heatmap.set_xticks(np.arange(len(counts)), counts)
    ax_heatmap.set_yticks(
        np.arange(len(METHODS)),
        [label for _, label in METHODS],
    )
    ax_heatmap.tick_params(axis="both", labelsize=10)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            ax_heatmap.text(
                col_idx,
                row_idx,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7.2,
                color=(
                    "white"
                    if image.norm(value) > 0.52
                    else "#1f2937"
                ),
            )
    colorbar = fig.colorbar(image, ax=ax_heatmap, pad=0.025, fraction=0.05)
    colorbar.set_label("Goodput (tokens/s)", fontsize=9.5, labelpad=5)
    colorbar.ax.tick_params(labelsize=8)

    fig.subplots_adjust(
        left=0.09,
        right=0.91,
        bottom=0.19,
        top=0.97,
        wspace=0.40,
    )
    save_figure(fig, ROOT / "figures", OUTPUT_STEM)


def main() -> None:
    rows = summarize()
    write_outputs(rows)
    plot(rows)
    print(ROOT / "figures" / f"{OUTPUT_STEM}.pdf")


if __name__ == "__main__":
    main()
