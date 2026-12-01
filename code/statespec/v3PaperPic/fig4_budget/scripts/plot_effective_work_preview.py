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
    configure_matplotlib,
    grouped_summary,
    read_jsonl,
    save_figure,
)

import matplotlib.pyplot as plt


FIG_ROOT = V3_ROOT / "fig4_budget"
FIGURE_SIZE = (6.8, 2.8)
METRICS = [
    "goodput_accepted",
    "avg_round_latency",
    "acceptance_rate",
    "drafted_nodes_per_round",
    "accepted_tokens_per_round",
]


def summarize() -> list[dict]:
    rows = read_jsonl(FIG_ROOT / "results" / "budget_raw.jsonl")
    for row in rows:
        total_rounds = int(row["total_rounds"])
        if total_rounds <= 0:
            raise ValueError(f"Invalid total_rounds in {row['run_id']}")
        row["budget"] = int(row["target_token_budget"])
        row["drafted_nodes_per_round"] = (
            float(row["total_drafted"]) / total_rounds
        )
        row["accepted_tokens_per_round"] = (
            float(row["total_accepted"]) / total_rounds
        )
    result = grouped_summary(rows, ["budget"], METRICS)
    return sorted(result, key=lambda row: row["budget"])


def write_outputs(rows: list[dict]) -> None:
    result_dir = FIG_ROOT / "results"
    payload = {
        "experiment": "fig4_budget_effective_work_preview",
        "source": "budget_raw.jsonl",
        "ci": "95% normal confidence interval across paired seeds",
        "definitions": {
            "drafted_nodes_per_round": "total_drafted / total_rounds",
            "accepted_tokens_per_round": "total_accepted / total_rounds",
        },
        "rows": rows,
    }
    (result_dir / "budget_effective_work_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    with (result_dir / "budget_effective_work_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict]) -> None:
    configure_matplotlib()
    fig, (ax_tradeoff, ax_work) = plt.subplots(
        1,
        2,
        figsize=FIGURE_SIZE,
        gridspec_kw={"width_ratios": [1.12, 1.0]},
    )

    budgets = np.array([row["budget"] for row in rows], dtype=float)
    latency = np.array([row["avg_round_latency"] for row in rows])
    latency_ci = np.array([row["avg_round_latency_ci95"] for row in rows])
    goodput = np.array([row["goodput_accepted"] for row in rows])
    goodput_ci = np.array([row["goodput_accepted_ci95"] for row in rows])
    acceptance = np.array([row["acceptance_rate"] * 100 for row in rows])

    sizes = 34 + 1.8 * (acceptance - acceptance.min())
    points = ax_tradeoff.scatter(
        latency,
        goodput,
        c=budgets,
        s=sizes,
        cmap="viridis",
        edgecolors="white",
        linewidths=0.65,
        zorder=3,
    )
    ax_tradeoff.errorbar(
        latency,
        goodput,
        xerr=latency_ci,
        yerr=goodput_ci,
        fmt="none",
        ecolor="#687386",
        elinewidth=0.7,
        capsize=2,
        alpha=0.75,
        zorder=2,
    )
    label_offsets = {
        16: (5, 4),
        24: (-13, 10),
        32: (5, -12),
        40: (5, 4),
        48: (5, 5),
        64: (5, 4),
        80: (5, 4),
    }
    for row, x_value, y_value in zip(rows, latency, goodput):
        ax_tradeoff.annotate(
            str(row["budget"]),
            (x_value, y_value),
            xytext=label_offsets[row["budget"]],
            textcoords="offset points",
            fontsize=8.5,
        )
    ax_tradeoff.set_xlabel("Average round latency (s)")
    ax_tradeoff.set_ylabel("Goodput (accepted tokens/s)")
    ax_tradeoff.grid()
    colorbar = fig.colorbar(points, ax=ax_tradeoff, pad=0.02, fraction=0.05)
    colorbar.set_label("Verification budget", fontsize=10)
    colorbar.ax.tick_params(labelsize=8.5)

    drafted = np.array([row["drafted_nodes_per_round"] for row in rows])
    drafted_ci = np.array(
        [row["drafted_nodes_per_round_ci95"] for row in rows]
    )
    accepted = np.array([row["accepted_tokens_per_round"] for row in rows])
    accepted_ci = np.array(
        [row["accepted_tokens_per_round_ci95"] for row in rows]
    )
    x = np.arange(len(rows))
    width = 0.36
    ax_work.bar(
        x - width / 2,
        drafted,
        width,
        yerr=drafted_ci,
        capsize=2,
        color="#687386",
        label="Drafted nodes",
        error_kw={"elinewidth": 0.7, "capthick": 0.7},
    )
    ax_work.bar(
        x + width / 2,
        accepted,
        width,
        yerr=accepted_ci,
        capsize=2,
        color="#1f5a99",
        label="Accepted tokens",
        error_kw={"elinewidth": 0.7, "capthick": 0.7},
    )
    ax_work.set_xlabel("Verification budget")
    ax_work.set_ylabel("Per-round count")
    ax_work.set_xticks(x, [str(int(item)) for item in budgets])
    ax_work.tick_params(axis="x", labelsize=11)
    upper = max(
        np.max(drafted + drafted_ci),
        np.max(accepted + accepted_ci),
    )
    ax_work.set_ylim(0, max(12.0, np.ceil(upper + 0.5)))
    ax_work.grid(axis="y")
    ax_work.legend(
        frameon=False,
        loc="upper center",
        ncol=2,
        columnspacing=1.2,
        handletextpad=0.5,
        fontsize=8.4,
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.975,
        bottom=0.23,
        top=0.96,
        wspace=0.38,
    )
    save_figure(
        fig,
        FIG_ROOT / "figures",
        "fig4_budget_effective_work_preview",
    )


def main() -> None:
    rows = summarize()
    write_outputs(rows)
    plot(rows)
    print(
        FIG_ROOT
        / "figures"
        / "fig4_budget_effective_work_preview.pdf"
    )


if __name__ == "__main__":
    main()
