from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.plot_style import configure_matplotlib, save_figure

import matplotlib.pyplot as plt


ROOT = V3_ROOT / "scorer_calibration"
FIGURE_SIZE = (3.6, 2.6)
PREDICTED_COLOR = "#8fb6d9"
EMPIRICAL_COLOR = "#1f5a99"
CONNECTOR_COLOR = "#aeb7c2"


def read_bins() -> list[dict]:
    path = ROOT / "results" / "calibration_summary.json"
    with path.open("r", encoding="utf-8") as handle:
        bins = json.load(handle)["bins"]
    if len(bins) != 10:
        raise ValueError(f"Expected 10 calibration bins, found {len(bins)}")
    return bins


def plot(bins: list[dict]) -> None:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    x = [int(row["bin"]) for row in bins]
    predicted = [
        float(row["mean_predicted_score"]) * 100 for row in bins
    ]
    empirical = [
        float(row["empirical_acceptance"]) * 100 for row in bins
    ]

    ax.vlines(
        x,
        [min(left, right) for left, right in zip(predicted, empirical)],
        [max(left, right) for left, right in zip(predicted, empirical)],
        color=CONNECTOR_COLOR,
        linewidth=1.5,
        zorder=1,
    )
    ax.scatter(
        x,
        predicted,
        s=34,
        marker="o",
        facecolor="white",
        edgecolor=PREDICTED_COLOR,
        linewidth=1.5,
        label="Predicted acceptance",
        zorder=3,
    )
    ax.scatter(
        x,
        empirical,
        s=34,
        marker="o",
        facecolor=EMPIRICAL_COLOR,
        edgecolor="white",
        linewidth=0.6,
        label="Empirical acceptance",
        zorder=4,
    )

    ax.set_xlabel("Score quantile (low to high)")
    ax.set_ylabel("Acceptance probability (%)")
    ax.set_xticks(x)
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y")
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=8.4,
        handletextpad=0.45,
        labelspacing=0.35,
    )

    fig.subplots_adjust(
        left=0.18,
        right=0.985,
        bottom=0.24,
        top=0.96,
    )
    save_figure(
        fig,
        ROOT / "figures",
        "scorer_calibration_dumbbell_preview",
    )


def main() -> None:
    bins = read_bins()
    plot(bins)
    print(
        json.dumps(
            {
                "status": "generated",
                "bins": len(bins),
                "output_stem": "scorer_calibration_dumbbell_preview",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
