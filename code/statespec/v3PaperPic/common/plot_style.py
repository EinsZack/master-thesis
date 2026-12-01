from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


V3_ROOT = Path(__file__).resolve().parents[1]
TIMES_FONT_PATH = Path(
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf"
)

COLORS = {
    "StateSpec": "#1f5a99",
    "StateSpec v3": "#1f5a99",
    "Equal-Budget Tree": "#2a9d8f",
    "Static Chain": "#687386",
    "GoodSpeed": "#e76f51",
    "DSSD": "#8b5fbf",
    "fixed": "#687386",
    "proportional": "#1f5a99",
}

MARKERS = {
    "StateSpec": "o",
    "StateSpec v3": "o",
    "Equal-Budget Tree": "D",
    "Static Chain": "s",
    "GoodSpeed": "^",
    "DSSD": "P",
    "fixed": "s",
    "proportional": "o",
}

HATCHES = ("", "//", "\\\\", "xx", "..")

SINGLE_COLUMN = (3.45, 2.55)
DOUBLE_COLUMN = (7.05, 2.65)
GENERAL_FIGURE = (6.8, 3.4)


def configure_matplotlib() -> None:
    if not TIMES_FONT_PATH.exists():
        raise RuntimeError(
            f"Required Times New Roman font is missing: {TIMES_FONT_PATH}"
        )
    font_manager.fontManager.addfont(str(TIMES_FONT_PATH))
    family_name = font_manager.FontProperties(
        fname=str(TIMES_FONT_PATH)
    ).get_name()
    if "Times New Roman" not in family_name:
        raise RuntimeError(
            f"Unexpected font family in {TIMES_FONT_PATH}: {family_name}"
        )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [family_name],
            "mathtext.fontset": "stix",
            "font.size": 12,
            "axes.labelsize": 12,
            "axes.titlesize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 10,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": "#d9dde3",
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.75,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.0,
            "figure.dpi": 150,
            "savefig.dpi": 400,
            # Fixed canvases keep paired IEEE subfigures exactly the same
            # physical and pixel dimensions regardless of label length.
            "savefig.bbox": None,
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def mean_ci95(values: Sequence[float]) -> Tuple[float, float]:
    clean = [float(value) for value in values]
    if not clean:
        return 0.0, 0.0
    mean = statistics.fmean(clean)
    if len(clean) < 2:
        return mean, 0.0
    sem = statistics.stdev(clean) / math.sqrt(len(clean))
    return mean, 1.96 * sem


def grouped_summary(
    rows: Iterable[Dict[str, Any]],
    group_keys: Sequence[str],
    metrics: Sequence[str],
) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row[item] for item in group_keys)
        groups.setdefault(key, []).append(row)

    summary: List[Dict[str, Any]] = []
    for key, group in groups.items():
        item = dict(zip(group_keys, key))
        item["repeats"] = len(group)
        for metric in metrics:
            mean, ci = mean_ci95([float(row[metric]) for row in group])
            item[metric] = mean
            item[f"{metric}_ci95"] = ci
        summary.append(item)
    return summary


def plot_line_with_ci(
    ax,
    x: Sequence[float],
    y: Sequence[float],
    ci: Sequence[float],
    *,
    label: str,
    color: str | None = None,
    marker: str | None = None,
) -> None:
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    ci_values = np.asarray(ci, dtype=float)
    line_color = color or COLORS.get(label, "#333333")
    ax.plot(
        x_values,
        y_values,
        label=label,
        color=line_color,
        marker=marker or MARKERS.get(label, "o"),
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=3,
    )
    if np.any(ci_values > 0):
        ax.fill_between(
            x_values,
            y_values - ci_values,
            y_values + ci_values,
            color=line_color,
            alpha=0.14,
            linewidth=0,
            zorder=1,
        )


def save_figure(fig, directory: Path, stem: str) -> Dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    png = directory / f"{stem}.png"
    pdf = directory / f"{stem}.pdf"
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}
