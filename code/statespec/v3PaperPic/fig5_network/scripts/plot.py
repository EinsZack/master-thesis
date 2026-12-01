from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.plot_style import (
    COLORS,
    DOUBLE_COLUMN,
    MARKERS,
    SINGLE_COLUMN,
    configure_matplotlib,
    grouped_summary,
    plot_line_with_ci,
    read_jsonl,
    save_figure,
)
from common.result_io import write_csv, write_json

import matplotlib.pyplot as plt


ROOT = V3_ROOT / "fig5_network"
METHODS = [
    ("static_chain", "Static Chain"),
    ("goodspeed", "GoodSpeed"),
    ("dssd", "DSSD"),
    ("statespec", "StateSpec"),
]
METRICS = ["goodput", "avg_round_latency"]


def summarize() -> list[dict]:
    rows = read_jsonl(ROOT / "results" / "network_raw.jsonl")
    summary = grouped_summary(
        rows,
        ["method", "network_latency_scale"],
        METRICS,
    )
    return sorted(
        summary,
        key=lambda row: (
            [item[0] for item in METHODS].index(row["method"]),
            row["network_latency_scale"],
        ),
    )


def draw_panel(ax, rows: list[dict], metric: str) -> None:
    for method, label in METHODS:
        selected = [
            row for row in rows if row["method"] == method
        ]
        plot_line_with_ci(
            ax,
            [row["network_latency_scale"] for row in selected],
            [row[metric] for row in selected],
            [row[f"{metric}_ci95"] for row in selected],
            label=label,
            color=COLORS[label],
            marker=MARKERS[label],
        )
    ax.set_xlabel("Network latency multiplier")
    ax.set_ylabel(
        "Goodput (accepted tokens/s)"
        if metric == "goodput"
        else "Average round latency (s)"
    )
    ax.set_xticks([1, 2, 4, 8, 12, 16, 20])
    ax.grid()


def plot(rows: list[dict]) -> None:
    configure_matplotlib()
    figure_dir = ROOT / "figures"

    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COLUMN)
    draw_panel(axes[0], rows, "goodput")
    draw_panel(axes[1], rows, "avg_round_latency")
    axes[0].text(
        0.98, 0.95, "(a)", transform=axes[0].transAxes, fontsize=11,
        ha="right", va="top",
    )
    axes[1].text(
        0.02, 0.95, "(b)", transform=axes[1].transAxes, fontsize=11,
        ha="left", va="top",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.20,
        top=0.78,
        wspace=0.34,
    )
    save_figure(fig, figure_dir, "fig5_network_combined")

    for metric, suffix in (
        ("goodput", "goodput"),
        ("avg_round_latency", "round_latency"),
    ):
        fig, ax = plt.subplots(figsize=SINGLE_COLUMN)
        draw_panel(ax, rows, metric)
        ax.legend(
            frameon=False,
            ncol=2,
            fontsize=7.8,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.19),
        )
        fig.subplots_adjust(left=0.18, right=0.98, bottom=0.20, top=0.82)
        save_figure(fig, figure_dir, f"fig5_network_{suffix}")


def main() -> None:
    rows = summarize()
    write_csv(ROOT / "results" / "network_summary.csv", rows)
    write_json(
        ROOT / "results" / "network_summary.json",
        {
            "ci": "95% normal confidence interval across five paired seeds",
            "rows": rows,
        },
    )
    plot(rows)
    print(ROOT / "figures" / "fig5_network_combined.pdf")


if __name__ == "__main__":
    main()
