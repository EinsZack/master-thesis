from __future__ import annotations

import csv
import json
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

import matplotlib.pyplot as plt


FIG_ROOT = V3_ROOT / "fig3_ablation"
ORDER = [
    ("StateSpec", "Full"),
    ("w/o Budget Scheduler", "$-$Sched."),
    ("w/o Tree Constructor", "$-$Tree"),
    ("w/o Both", "$-$Both"),
]
COLORS = ["#1f5a99", "#2a9d8f", "#e9a23b", "#7b8492"]
METRICS = [
    ("goodput_accepted", "Goodput\n(tokens/s)", 1.0, "higher"),
    ("avg_round_latency", "Round latency\n(s)", 1.0, "lower"),
    ("acceptance_rate", "Acceptance rate\n(%)", 100.0, "higher"),
]


def load_and_summarize() -> list[dict]:
    rows = read_jsonl(FIG_ROOT / "results" / "statespec_raw.jsonl")
    rows += read_jsonl(FIG_ROOT / "results" / "chain_raw.jsonl")
    summary = grouped_summary(
        rows,
        ["paper_method"],
        [metric[0] for metric in METRICS],
    )
    by_method = {row["paper_method"]: row for row in summary}
    missing = [name for name, _ in ORDER if name not in by_method]
    if missing:
        raise RuntimeError(f"Missing ablation variants: {missing}")
    return [by_method[name] for name, _ in ORDER]


def write_outputs(rows: list[dict]) -> None:
    results_dir = FIG_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "ablation_summary.json").write_text(
        json.dumps(
            {
                "experiment": "fig3_ablation",
                "ci": "95% normal confidence interval across paired seeds",
                "rows": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with (results_dir / "ablation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict]) -> None:
    configure_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=DOUBLE_COLUMN)
    x = np.arange(len(rows))

    for ax, (metric, ylabel, scale, direction) in zip(axes, METRICS):
        values = np.array([row[metric] * scale for row in rows])
        errors = np.array([row[f"{metric}_ci95"] * scale for row in rows])
        bars = ax.bar(
            x,
            values,
            yerr=errors,
            capsize=2.5,
            width=0.68,
            color=COLORS,
            edgecolor="white",
            linewidth=0.6,
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
        )
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [label for _, label in ORDER])
        ax.tick_params(axis="x", labelsize=9.5, pad=2)
        ax.grid(axis="y")
        ax.margins(x=0.05)
        ax.text(
            0.98,
            0.96,
            "$\\uparrow$" if direction == "higher" else "$\\downarrow$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=13,
        )
        offset = max(values) * 0.025
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                f"{value:.1f}" if metric != "avg_round_latency" else f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
        ax.set_ylim(0, max(values + errors) * 1.19)

    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.19, top=0.98, wspace=0.42)
    save_figure(fig, FIG_ROOT / "figures", "fig3_ablation")


def main() -> None:
    rows = load_and_summarize()
    write_outputs(rows)
    plot(rows)
    print(FIG_ROOT / "figures" / "fig3_ablation.pdf")


if __name__ == "__main__":
    main()
