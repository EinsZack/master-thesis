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
METHODS = [
    ("static_chain", "Static Chain"),
    ("goodspeed", "GoodSpeed"),
    ("statespec", "StateSpec"),
]


def summarize() -> list[dict]:
    rows = read_jsonl(ROOT / "results" / "scalability_raw.jsonl")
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


def scaling_efficiency(
    rows: list[dict],
    method: str,
    num_devices: int,
) -> float:
    method_rows = [
        row
        for row in rows
        if row["method"] == method
        and row["budget_regime"] == "proportional"
    ]
    baseline = next(
        row["goodput"] for row in method_rows if row["num_devices"] == 4
    )
    value = next(
        row["goodput"]
        for row in method_rows
        if row["num_devices"] == num_devices
    )
    return (value / baseline) / (num_devices / 4.0)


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
    fixed = [
        next(
            row["goodput"]
            for row in state_rows
            if row["budget_regime"] == "fixed"
            and row["num_devices"] == count
        )
        for count in counts
    ]
    fixed_ci = [
        next(
            row["goodput_ci95"]
            for row in state_rows
            if row["budget_regime"] == "fixed"
            and row["num_devices"] == count
        )
        for count in counts
    ]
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
    width = 0.38
    ax_bars.bar(
        x - width / 2,
        fixed,
        width,
        yerr=fixed_ci,
        capsize=2,
        color="#687386",
        label="Fixed budget (40)",
        error_kw={"elinewidth": 0.7, "capthick": 0.7},
    )
    ax_bars.bar(
        x + width / 2,
        proportional,
        width,
        yerr=proportional_ci,
        capsize=2,
        color="#1f5a99",
        label="Proportional (10/device)",
        error_kw={"elinewidth": 0.7, "capthick": 0.7},
    )
    ax_bars.set_xlabel("Number of draft devices")
    ax_bars.set_ylabel("StateSpec goodput (tokens/s)")
    ax_bars.set_xticks(x, [str(count) for count in counts])
    ax_bars.tick_params(axis="x", labelsize=10)
    ax_bars.grid(axis="y")
    ax_bars.legend(frameon=False, fontsize=8.2, loc="upper left")

    matrix = np.array(
        [
            [
                scaling_efficiency(rows, method, count)
                for count in counts
            ]
            for method, _ in METHODS
        ]
    )
    image = ax_heatmap.imshow(
        matrix,
        cmap="YlGnBu",
        vmin=max(0.0, float(matrix.min()) - 0.05),
        vmax=min(1.05, float(matrix.max()) + 0.03),
        aspect="auto",
    )
    ax_heatmap.set_xlabel("Number of draft devices")
    ax_heatmap.set_ylabel("Method")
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
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.2,
                color="white" if value > np.median(matrix) else "#1f2937",
            )
    colorbar = fig.colorbar(image, ax=ax_heatmap, pad=0.025, fraction=0.05)
    colorbar.set_label("Scaling efficiency", fontsize=9.5)
    colorbar.ax.tick_params(labelsize=8)

    fig.subplots_adjust(
        left=0.09,
        right=0.97,
        bottom=0.19,
        top=0.97,
        wspace=0.36,
    )
    save_figure(fig, ROOT / "figures", "fig7_scalability")


def main() -> None:
    rows = summarize()
    write_csv(ROOT / "results" / "scalability_summary.csv", rows)
    write_json(
        ROOT / "results" / "scalability_summary.json",
        {
            "ci": "95% normal confidence interval across five paired seeds",
            "rows": rows,
        },
    )
    plot(rows)
    print(ROOT / "figures" / "fig7_scalability.pdf")


if __name__ == "__main__":
    main()
