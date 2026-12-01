from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.plot_style import (
    configure_matplotlib,
    read_jsonl,
    save_figure,
)
from common.result_io import write_csv, write_json

import matplotlib.pyplot as plt


ROOT = V3_ROOT / "scorer_calibration"
POSITIVE_WEIGHT = 2.0
FIGURE_SIZE = (6.8, 2.6)
REJECTED_COLOR = "#7b8492"
ACCEPTED_COLOR = "#2a9d8f"
PREDICTED_COLOR = "#d97706"
VERIFIED_COLOR = "#1f5a99"


def undo_positive_class_weight(scores: np.ndarray) -> np.ndarray:
    """Recover an acceptance posterior from weighted-BCE sigmoid output."""
    denominator = POSITIVE_WEIGHT - (POSITIVE_WEIGHT - 1.0) * scores
    return np.clip(scores / np.maximum(1e-12, denominator), 0.0, 1.0)


def rank_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start + 1
        while (
            end < len(scores)
            and scores[order[end]] == scores[order[start]]
        ):
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    positive_rank_sum = float(ranks[labels == 1].sum())
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def quantile_bins(
    scores: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 10,
) -> list[dict]:
    order = np.argsort(scores)
    chunks = np.array_split(order, num_bins)
    rows = []
    for index, chunk in enumerate(chunks):
        if len(chunk) == 0:
            continue
        rows.append(
            {
                "bin": index + 1,
                "count": int(len(chunk)),
                "score_min": float(scores[chunk].min()),
                "score_max": float(scores[chunk].max()),
                "mean_predicted_score": float(scores[chunk].mean()),
                "empirical_acceptance": float(labels[chunk].mean()),
            }
        )
    return rows


def metrics(scores: np.ndarray, labels: np.ndarray, bins: list[dict]) -> dict:
    total = len(scores)
    ece = sum(
        row["count"]
        / total
        * abs(
            row["mean_predicted_score"]
            - row["empirical_acceptance"]
        )
        for row in bins
    )
    return {
        "heldout_nodes": total,
        "positive_nodes": int(labels.sum()),
        "positive_rate": float(labels.mean()),
        "brier_score": float(np.mean((scores - labels) ** 2)),
        "ece_equal_frequency_10_bins": float(ece),
        "auroc": float(rank_auc(scores, labels)),
        "mean_score_positive": float(scores[labels == 1].mean()),
        "mean_score_negative": float(scores[labels == 0].mean()),
    }


def plot(scores: np.ndarray, labels: np.ndarray, bins: list[dict]) -> None:
    configure_matplotlib()
    fig, (ax_hist, ax_calibration) = plt.subplots(
        1,
        2,
        figsize=FIGURE_SIZE,
        gridspec_kw={"width_ratios": [1.0, 1.08]},
    )

    boundaries = np.linspace(0.0, 1.0, 16)
    rejected_count = int((labels == 0).sum())
    accepted_count = int((labels == 1).sum())
    ax_hist.hist(
        scores[labels == 0],
        bins=boundaries,
        density=True,
        alpha=0.72,
        color=REJECTED_COLOR,
        label=f"Rejected ($n={rejected_count:,}$)",
    )
    ax_hist.hist(
        scores[labels == 1],
        bins=boundaries,
        density=True,
        alpha=0.72,
        color=ACCEPTED_COLOR,
        label=f"Accepted ($n={accepted_count:,}$)",
    )
    ax_hist.set_xlabel("Predicted acceptance probability")
    ax_hist.set_ylabel("Density")
    ax_hist.set_xlim(0, 1)
    ax_hist.grid(axis="y")
    ax_hist.legend(frameon=False, fontsize=8.4)

    x = np.array([int(row["bin"]) for row in bins])
    predicted = [row["mean_predicted_score"] * 100 for row in bins]
    verified = [row["empirical_acceptance"] * 100 for row in bins]
    ax_calibration.plot(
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
    ax_calibration.plot(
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
    ax_calibration.set_xlabel("Score quantile (low to high)")
    ax_calibration.set_ylabel("Node acceptance (%)")
    ax_calibration.set_xticks(x)
    ax_calibration.set_xlim(0.5, 10.5)
    ax_calibration.set_ylim(0, 105)
    ax_calibration.set_yticks([0, 25, 50, 75, 100])
    ax_calibration.grid(axis="y")
    ax_calibration.legend(
        loc="lower right",
        frameon=False,
        fontsize=8.4,
        handlelength=2.1,
        handletextpad=0.55,
        labelspacing=0.35,
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.24,
        top=0.96,
        wspace=0.34,
    )
    save_figure(fig, ROOT / "figures", "scorer_calibration")


def main() -> None:
    records = read_jsonl(
        ROOT / "results" / "heldout_predictions.jsonl"
    )
    raw_scores = np.array([row["score"] for row in records], dtype=float)
    scores = undo_positive_class_weight(raw_scores)
    labels = np.array([row["label"] for row in records], dtype=int)
    bins = quantile_bins(scores, labels)
    summary = metrics(scores, labels, bins)
    raw_bins = quantile_bins(raw_scores, labels)
    raw_summary = metrics(raw_scores, labels, raw_bins)
    write_csv(ROOT / "results" / "calibration_bins.csv", bins)
    write_json(
        ROOT / "results" / "calibration_summary.json",
        {
            "probability_definition": {
                "training_loss": "weighted binary cross-entropy",
                "positive_weight": POSITIVE_WEIGHT,
                "raw_output": "q = sigmoid(MLP logit)",
                "reported_probability": "p = q / (w - (w - 1) * q)",
                "rationale": (
                    "Analytic inverse of the posterior shift induced by "
                    "positive-class weighting; the transform is monotonic "
                    "and does not change node ranking or AUROC."
                ),
            },
            "metrics": summary,
            "raw_weighted_output_metrics": raw_summary,
            "bins": bins,
            "raw_weighted_output_bins": raw_bins,
        },
    )
    plot(scores, labels, bins)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
