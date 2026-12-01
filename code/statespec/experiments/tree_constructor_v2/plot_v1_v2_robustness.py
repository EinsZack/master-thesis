import csv
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent / "robustness"
RESULT_CSV = BASE_DIR / "results/v1_v2_robustness.csv"
FIG_DIR = BASE_DIR / "figures"


def load_rows():
    with RESULT_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in [
            "num_devices",
            "budget",
            "budget_per_device",
            "goodput_accepted",
            "avg_round_latency",
            "acceptance_rate",
            "budget_utilization",
        ]:
            row[key] = float(row[key])
    return rows


def style():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 13,
            "axes.labelsize": 14,
            "axes.titlesize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_line(rows, experiment, x_key, x_label, filename):
    subset = [row for row in rows if row["experiment"] == experiment]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)
    metrics = [
        ("goodput_accepted", "Goodput (tok/s)"),
        ("avg_round_latency", "Round latency (s)"),
        ("acceptance_rate", "Acceptance rate"),
    ]
    colors = {"v1": "#4C78A8", "v2": "#F58518"}
    labels = {"v1": "StateSpec-v1", "v2": "StateSpec-v2"}

    for ax, (metric, ylabel) in zip(axes, metrics):
        for constructor in ["v1", "v2"]:
            data = sorted(
                [row for row in subset if row["constructor"] == constructor],
                key=lambda row: row[x_key],
            )
            ax.plot(
                [row[x_key] for row in data],
                [row[metric] for row in data],
                marker="o",
                linewidth=2,
                color=colors[constructor],
                label=labels[constructor],
            )
        ax.set_xlabel(x_label)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    axes[0].legend(frameon=False)
    out_png = FIG_DIR / f"{filename}.png"
    out_pdf = FIG_DIR / f"{filename}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


def plot_dataset(rows):
    subset = [row for row in rows if row["experiment"] == "dataset"]
    datasets = ["gsm8k", "humaneval"]
    x = range(len(datasets))
    width = 0.36
    colors = {"v1": "#4C78A8", "v2": "#F58518"}
    labels = {"v1": "StateSpec-v1", "v2": "StateSpec-v2"}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)
    metrics = [
        ("goodput_accepted", "Goodput (tok/s)"),
        ("avg_round_latency", "Round latency (s)"),
        ("acceptance_rate", "Acceptance rate"),
    ]
    for ax, (metric, ylabel) in zip(axes, metrics):
        for offset, constructor in [(-width / 2, "v1"), (width / 2, "v2")]:
            values = []
            for dataset in datasets:
                row = next(
                    row for row in subset
                    if row["dataset"] == dataset and row["constructor"] == constructor
                )
                values.append(row[metric])
            ax.bar(
                [pos + offset for pos in x],
                values,
                width=width,
                color=colors[constructor],
                label=labels[constructor],
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels(["GSM8K", "HumanEval"])
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    axes[0].legend(frameon=False)
    out_png = FIG_DIR / "dataset_transfer.png"
    out_pdf = FIG_DIR / "dataset_transfer.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


def main():
    style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    outputs = []
    outputs.extend(plot_line(rows, "budget", "budget", "Verification budget", "budget_robustness"))
    outputs.extend(plot_line(rows, "devices", "num_devices", "# draft devices", "device_robustness"))
    outputs.extend(plot_dataset(rows))
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
