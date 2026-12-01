import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULT_DIR = Path("motivation/results")
FIG_DIR = Path("motivation/figures")

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.weight": "normal",
    "axes.labelweight": "normal",
    "axes.titleweight": "normal",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 20,
}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_summary(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def apply_style() -> None:
    plt.rcParams.update({"font.size": 18, **PLOT_STYLE})


def plot_observation_1(result_dir: Path, fig_dir: Path, summary: Dict) -> Dict:
    rows = read_csv(result_dir / "obs1_ready_times.csv")
    rounds = sorted({int(r["round"]) for r in rows})
    mean_ready = []
    max_ready = []
    for round_idx in rounds:
        erows = [r for r in rows if int(r["round"]) == round_idx and r["policy"] == "Equal allocation"]
        mean_ready.append(float(erows[0]["mean_ready_time_s"]))
        max_ready.append(float(erows[0]["max_ready_time_s"]))

    rounds_arr = np.array(rounds)
    mean_arr = np.array(mean_ready) * 1000
    max_arr = np.array(max_ready) * 1000

    apply_style()
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(rounds_arr, mean_arr, color="#2563eb", lw=2.2, label="Mean device ready time")
    ax.plot(rounds_arr, max_arr, color="#dc2626", lw=2.2, label="Max device ready time")
    ax.fill_between(rounds_arr, mean_arr, max_arr, color="#fecaca", alpha=0.38)
    ax.set_xlabel("Draft-verification round", fontsize=14)
    ax.set_ylabel("Draft + transmission ready time", fontsize=14)
    ax.set_title("Observation 1: equal allocation creates straggler waiting", fontsize=18, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        borderaxespad=0.0,
        prop={"weight": "normal", "size": 14},
    )
    note = (
        f"Avg mean ready time: {np.mean(mean_arr):.1f} ms\n"
        f"Avg max ready time: {np.mean(max_arr):.1f} ms\n"
        f"Avg straggler gap: {np.mean(max_arr - mean_arr):.1f} ms"
    )
    ax.text(
        0.02,
        0.96,
        note,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d1d5db", alpha=0.9),
    )
    ax.tick_params(labelsize=12)
    fig.tight_layout()

    png_path = fig_dir / "observation1_straggler_ready_time.png"
    pdf_path = fig_dir / "observation1_straggler_ready_time.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    result = summary.get("observation_1", {})
    result.update({"png": str(png_path), "pdf": str(pdf_path)})
    return result


def plot_observation_2(result_dir: Path, fig_dir: Path, summary: Dict) -> Dict:
    rows = read_csv(result_dir / "obs2_static_chain_acceptance_trace.csv")
    rounds = np.array([int(r["round"]) for r in rows])
    accepted = np.array([int(r["accepted"]) for r in rows])
    rejected = np.array([int(r["rejected"]) for r in rows])
    rates = np.array([float(r["acceptance_rate"]) for r in rows])

    apply_style()
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.bar(rounds, accepted, color="#16a34a", alpha=0.75, label="Accepted tokens")
    ax.bar(rounds, rejected, bottom=accepted, color="#f97316", alpha=0.72, label="Rejected tokens")
    ax.set_xlabel("Autoregressive draft-verification round", fontsize=14)
    ax.set_ylabel("Drafted tokens per round", fontsize=14)
    ax.set_ylim(0, max(int((accepted + rejected).max()) + 1, 11))
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        borderaxespad=0.0,
        prop={"weight": "normal", "size": 14},
    )
    ax.set_title("Observation 2: fixed chain drafting has unstable acceptance", fontsize=18, pad=10)
    note = f"mean={np.mean(rates) * 100:.1f}%, std={np.std(rates) * 100:.1f}%"
    ax.text(
        0.02,
        0.96,
        note,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d1d5db", alpha=0.9),
    )
    ax.tick_params(labelsize=12)
    fig.tight_layout()

    png_path = fig_dir / "observation2_static_chain_acceptance.png"
    pdf_path = fig_dir / "observation2_static_chain_acceptance.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    result = summary.get("observation_2", {})
    result.update({"png": str(png_path), "pdf": str(pdf_path)})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", default=str(RESULT_DIR))
    parser.add_argument("--fig_dir", default=str(FIG_DIR))
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_path = result_dir / "motivation_summary.json"
    summary = load_summary(summary_path)
    plot_summary = {
        "observation_1": plot_observation_1(result_dir, fig_dir, summary),
        "observation_2": plot_observation_2(result_dir, fig_dir, summary),
    }
    plot_summary_path = result_dir / "motivation_plot_summary.json"
    plot_summary_path.write_text(json.dumps(plot_summary, indent=2), encoding="utf-8")
    print(json.dumps(plot_summary, indent=2))


if __name__ == "__main__":
    main()
