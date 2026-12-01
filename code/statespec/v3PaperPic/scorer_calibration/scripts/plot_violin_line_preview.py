from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.plot_style import configure_matplotlib, read_jsonl, save_figure

import matplotlib.pyplot as plt


ROOT = V3_ROOT / "scorer_calibration"
FIGURE_SIZE = (6.8, 2.6)
PREDICTED_COLOR = "#d97706"
VERIFIED_COLOR = "#1f5a99"
POSITIVE_WEIGHT = 2.0


def corrected_probability(raw_scores: np.ndarray) -> np.ndarray:
    denominator = (
        POSITIVE_WEIGHT - (POSITIVE_WEIGHT - 1.0) * raw_scores
    )
    return np.clip(
        raw_scores / np.maximum(1e-12, denominator),
        0.0,
        1.0,
    )


def read_data() -> tuple[np.ndarray, np.ndarray, list[dict], float]:
    records = read_jsonl(
        ROOT / "results" / "heldout_predictions.jsonl"
    )
    raw_scores = np.array(
        [float(row["score"]) for row in records],
        dtype=float,
    )
    scores = corrected_probability(raw_scores)
    labels = np.array(
        [int(row["label"]) for row in records],
        dtype=int,
    )

    summary_path = ROOT / "results" / "calibration_summary.json"
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    bins = summary["bins"]
    auroc = float(summary["metrics"]["auroc"])

    if len(bins) != 10:
        raise ValueError(f"Expected 10 calibration bins, found {len(bins)}")
    if len(scores) != int(summary["metrics"]["heldout_nodes"]):
        raise ValueError("Prediction count does not match calibration summary")
    return scores, labels, bins, auroc


def add_distribution_panel(
    ax,
    scores: np.ndarray,
    labels: np.ndarray,
    auroc: float,
    *,
    scale_width_by_count: bool = False,
) -> None:
    rejected = scores[labels == 0]
    accepted = scores[labels == 1]
    values = [rejected, accepted]
    positions = [1, 2]
    colors = [PREDICTED_COLOR, VERIFIED_COLOR]
    if scale_width_by_count:
        largest_group = max(len(distribution) for distribution in values)
        widths = [
            0.72 * len(distribution) / largest_group
            for distribution in values
        ]
        category_labels = [
            f"Rejected\n($n={len(rejected):,}$)",
            f"Accepted\n($n={len(accepted):,}$)",
        ]
    else:
        widths = [0.72, 0.72]
        category_labels = ["Rejected", "Accepted"]

    violins = ax.violinplot(
        values,
        positions=positions,
        orientation="horizontal",
        widths=widths,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        points=200,
        bw_method=0.18,
    )
    for body, color in zip(violins["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_linewidth(0.9)
        body.set_alpha(0.78)

    for position, distribution, color in zip(
        positions,
        values,
        colors,
    ):
        q10, q25, median, q75, q90 = np.quantile(
            distribution,
            [0.10, 0.25, 0.50, 0.75, 0.90],
        )
        ax.hlines(
            position,
            q10,
            q90,
            color="white",
            linewidth=1.2,
            zorder=3,
        )
        ax.hlines(
            position,
            q25,
            q75,
            color="white",
            linewidth=4.2,
            zorder=4,
        )
        ax.scatter(
            [median],
            [position],
            s=27,
            marker="o",
            facecolor="white",
            edgecolor=color,
            linewidth=1.2,
            zorder=5,
        )

    ax.set_xlabel("Predicted acceptance probability")
    ax.set_yticks(positions, category_labels)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, 2.62)
    ax.grid(axis="x")
    annotation = f"AUROC = {auroc:.3f}"
    if scale_width_by_count:
        annotation += "\nWidth scaled by count"
    ax.text(
        0.03,
        0.96,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
    )


def add_calibration_panel(ax, bins: list[dict]) -> None:
    x = [int(row["bin"]) for row in bins]
    predicted = [
        float(row["mean_predicted_score"]) * 100 for row in bins
    ]
    verified = [
        float(row["empirical_acceptance"]) * 100 for row in bins
    ]

    ax.plot(
        x,
        predicted,
        color=PREDICTED_COLOR,
        linestyle=(0, (4, 2)),
        linewidth=1.7,
        marker="o",
        markersize=5.0,
        markerfacecolor="white",
        markeredgecolor=PREDICTED_COLOR,
        markeredgewidth=1.4,
        label="Predicted acceptance",
        zorder=3,
    )
    ax.plot(
        x,
        verified,
        color=VERIFIED_COLOR,
        linestyle="-",
        linewidth=1.8,
        marker="o",
        markersize=5.0,
        markerfacecolor=VERIFIED_COLOR,
        markeredgecolor="white",
        markeredgewidth=0.55,
        label="Verified acceptance",
        zorder=4,
    )

    ax.set_xlabel("Score quantile (low to high)")
    ax.set_ylabel("Node acceptance (%)")
    ax.set_xticks(x)
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y")
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=8.4,
        handlelength=2.1,
        handletextpad=0.55,
        labelspacing=0.35,
    )


def plot(
    scores: np.ndarray,
    labels: np.ndarray,
    bins: list[dict],
    auroc: float,
    *,
    scale_width_by_count: bool = False,
    output_stem: str = "scorer_calibration_violin_line_preview",
) -> None:
    configure_matplotlib()
    fig, (ax_distribution, ax_calibration) = plt.subplots(
        1,
        2,
        figsize=FIGURE_SIZE,
        gridspec_kw={"width_ratios": [1.0, 1.08]},
    )
    add_distribution_panel(
        ax_distribution,
        scores,
        labels,
        auroc,
        scale_width_by_count=scale_width_by_count,
    )
    add_calibration_panel(ax_calibration, bins)

    fig.subplots_adjust(
        left=0.14,
        right=0.99,
        bottom=0.24,
        top=0.96,
        wspace=0.40,
    )
    save_figure(
        fig,
        ROOT / "figures",
        output_stem,
    )


def main() -> None:
    scores, labels, bins, auroc = read_data()
    plot(scores, labels, bins, auroc)
    print(
        json.dumps(
            {
                "status": "generated",
                "heldout_nodes": len(scores),
                "auroc": auroc,
                "output_stem": (
                    "scorer_calibration_violin_line_preview"
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
