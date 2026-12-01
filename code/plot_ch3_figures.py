"""Generate unified-style Chinese vector PDF figures for Chapter 3 (FedFlas).
Uses ONLY original FedFlas data in /root/projects/master-thesis/code/fedflas/
(never touches revision_2026).
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

ROOT = Path("/root/projects/master-thesis")
FONT_PATH = ROOT / "latex/fonts/simhei.ttf"
OUT_DIR = ROOT / "latex/content/figures/ch03"
OUT_DIR.mkdir(parents=True, exist_ok=True)

fm.fontManager.addfont(str(FONT_PATH))
FONT_NAME = fm.FontProperties(fname=str(FONT_PATH)).get_name()

plt.rcParams.update({
    "font.family": FONT_NAME,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
})

def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)

# ------------------------------------------------------------------
# 1. ch3_epoch_latency.pdf: 4 datasets x 2 scenarios epoch latency
# Data directly from code/fedflas/fedflas_code/bargraph.py & makegraph.py
# (Scenario 1 = 3 EDs / 5 ESs; Scenario 2 = code scene 3 = 10 EDs / 5 ESs)
# ------------------------------------------------------------------
def plot_epoch_latency():
    methods = ["FedAvg", "SFL", "MergeSFL", "GAS", "FedFlas"]
    colors = ["#4C72B0", "#55A868", "#DD8452", "#8172B3", "#C44E52"]
    datasets = [
        ("(a) MNIST", {
            "场景1": [60.69, 47.14, 52.31, 52.35, 13.50],
            "场景2": [16.86, 14.22, 14.97, 14.99, 5.54],
        }),
        ("(b) FashionMNIST", {
            "场景1": [52.32, 41.61, 46.32, 46.10, 14.22],
            "场景2": [20.32, 15.13, 16.83, 15.92, 6.52],
        }),
        ("(c) CIFAR10", {
            "场景1": [719.98, 318.52, 366.69, 398.12, 70.77],
            "场景2": [257.22, 138.47, 154.70, 146.65, 57.23],
        }),
        ("(d) CIFAR100", {
            "场景1": [2592.26, 1193.61, 1373.55, 1831.16, 161.36],
            "场景2": [799.69, 354.66, 407.07, 382.05, 176.87],
        }),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.2))
    x = np.arange(2)
    w = 0.15
    handles = None
    for ax, (title, d) in zip(axes.flat, datasets):
        style_ax(ax)
        for i, m in enumerate(methods):
            vals = [d["场景1"][i], d["场景2"][i]]
            bars = ax.bar(x + (i - 2) * w, vals, width=w, color=colors[i],
                          edgecolor="white", linewidth=0.5, label=m, zorder=3)
            # Annotate FedFlas bars for clarity
            if m == "FedFlas":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v * 1.03,
                            f"{v:.1f}", ha="center", va="bottom", fontsize=7.5,
                            color="#C44E52", fontweight="bold")
        ax.set_title(title, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(["场景1（3终端）", "场景2（10终端）"])
        ax.set_ylabel("平均 epoch 时延（s）")
        ymax = max(max(d["场景1"]), max(d["场景2"]))
        ax.set_ylim(0, ymax * 1.15)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "ch3_epoch_latency.pdf", bbox_inches="tight")
    plt.close(fig)

# ------------------------------------------------------------------
# 2. ch3_convergence_loss.pdf: Scenario 2 training loss vs cumulative time
# Directly from code/fedflas/fedflas_code/graphdata/*/scene3_compare.csv
# ------------------------------------------------------------------
def plot_convergence_loss():
    base = ROOT / "code/fedflas/fedflas_code/graphdata"
    specs = [
        ("(a) MNIST", base / "mnistlog/scene3_compare.csv",
         {"fedavg": 16.861, "sfl": 14.217, "mergesfl": 14.974, "gas": 14.986,
          "fedflasNoShare": 5.542, "fedflas": 5.542}, 750),
        ("(b) FashionMNIST", base / "fmnistlog/scene3_compare.csv",
         {"fedavg": 20.317, "sfl": 15.134, "mergesfl": 16.834, "gas": 15.923,
          "fedflasNoShare": 6.521, "fedflas": 6.521}, 900),
        ("(c) CIFAR10", base / "cifar10log/scene3_compare.csv",
         {"fedavg": 257.224, "sfl": 138.471, "mergesfl": 154.697, "gas": 146.646,
          "fedflasNoShare": 57.234, "fedflas": 57.234}, 11500),
        ("(d) CIFAR100", base / "cifar100log/scene3_compare.csv",
         {"fedavg": 799.695, "sfl": 354.656, "mergesfl": 407.065, "gas": 382.050,
          "fedflasNoShare": 176.87, "fedflas": 176.87}, 36500),
    ]
    method_styles = [
        ("fedavg",         "FedAvg",    "#4C72B0", "--", 1.3),
        ("sfl",            "SFL",       "#55A868", "-.", 1.3),
        ("mergesfl",       "MergeSFL",  "#DD8452", ":",  1.5),
        ("gas",            "GAS",       "#8172B3", "--", 1.3),
        ("fedflasNoShare", "FedFlasNS", "#E377C2", "-.", 1.5),
        ("fedflas",        "FedFlas",   "#C44E52", "-",  2.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.2))
    handles = None
    for ax, (title, csv_path, etimes, xmax) in zip(axes.flat, specs):
        style_ax(ax)
        series = {k: [] for k, *_ in method_styles}
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) < 5:
                    continue
                split, m, loss = row[1].strip(), row[2].strip(), float(row[3])
                if split == "train" and m in series:
                    series[m].append(loss)
        for key, label, color, ls, lw in method_styles:
            ys = series[key]
            xs = [(i + 1) * etimes[key] for i in range(len(ys))]
            ax.plot(xs, ys, label=label, color=color, linestyle=ls, linewidth=lw,
                    zorder=5 if key == "fedflas" else 3)
        ax.set_title(title, pad=6)
        ax.set_xlabel("累计训练时间（s）")
        ax.set_ylabel("训练损失")
        ax.set_xlim(0, xmax)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "ch3_convergence_loss.pdf", bbox_inches="tight")
    plt.close(fig)

# ------------------------------------------------------------------
# 3. ch3_schedule_bw.pdf: Scheduling algorithms vs bandwidth (10-60 MB/s)
# Directly from code/fedflas/fedflas_code/linegraph.py
# ------------------------------------------------------------------
def plot_schedule_bw():
    bw = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    scene1 = {
        "RS+UO": [905.55, 668.83, 548.76, 477.64, 431.32, 399.65, 377.33, 360.71, 347.84, 336.99, 328.45],
        "RS+GO": [1013.71, 730.88, 591.47, 505.07, 448.48, 407.20, 378.06, 355.37, 335.56, 320.69, 307.57],
        "DQN":   [583.86, 462.74, 402.18, 365.85, 341.62, 324.32, 311.34, 301.25, 293.17, 286.57, 281.06],
        "SAC":   [610.68, 462.74, 374.87, 351.11, 341.62, 324.32, 317.82, 301.25, 297.13, 286.57, 281.06],
        "GWPPO": [535.83, 414.71, 354.15, 317.82, 293.59, 276.29, 263.31, 253.22, 242.10, 238.54, 233.03],
    }
    scene2 = {
        "RS+UO": [419.91, 355.63, 324.70, 268.66, 293.93, 285.21, 278.66, 273.42, 269.28, 265.96, 263.10],
        "RS+GO": [437.49, 343.81, 296.92, 268.66, 249.83, 236.81, 226.56, 218.79, 212.44, 207.38, 203.13],
        "DQN":   [315.32, 278.94, 260.75, 249.84, 242.56, 237.36, 233.47, 230.43, 228.01, 226.02, 224.37],
        "SAC":   [297.21, 283.31, 260.75, 271.58, 222.76, 219.25, 237.83, 234.80, 232.38, 232.57, 243.88],
        "GWPPO": [255.93, 217.43, 199.41, 188.33, 181.06, 175.86, 171.96, 168.93, 166.50, 164.52, 162.90],
    }
    styles = [
        ("RS+UO", "#999999", ":",  "o", 4.0, 1.3),
        ("RS+GO", "#555555", "--", "s", 4.0, 1.3),
        ("DQN",   "#4C72B0", "-.", "^", 4.5, 1.6),
        ("SAC",   "#DD8452", "-.", "v", 4.5, 1.6),
        ("GWPPO", "#C44E52", "-",  "*", 7.5, 2.2),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
    handles = None
    for ax, title, data in zip(axes, ["(a) 场景1（3终端、5服务器）", "(b) 场景2（10终端、5服务器）"], [scene1, scene2]):
        style_ax(ax)
        for name, color, ls, mk, ms, lw in styles:
            ax.plot(bw, data[name], label=name, color=color, linestyle=ls,
                    marker=mk, markersize=ms, linewidth=lw,
                    markeredgecolor="white", markeredgewidth=0.4,
                    zorder=10 if name == "GWPPO" else 3)
        ax.set_title(title, pad=6)
        ax.set_xlabel("端边传输带宽（MB/s）")
        ax.set_ylabel("平均 epoch 时延（s）")
        ax.set_xticks(bw[::2])
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT_DIR / "ch3_schedule_bw.pdf", bbox_inches="tight")
    plt.close(fig)

# ------------------------------------------------------------------
# 4. ch3_real_deploy.pdf: Real device latency bar + accuracy vs time
# Directly from bargraphreal.py & log/cifar10_real_env/compare726.csv
# ------------------------------------------------------------------
def plot_real_deploy():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1, 1.45]})
    style_ax(ax1)
    style_ax(ax2)

    methods = ["FedAvg", "SFL", "FedFlas"]
    times = [424.44, 242.16, 98.77]
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    bars = ax1.bar(methods, times, width=0.5, color=colors, edgecolor="white", linewidth=0.6, zorder=3)
    for b, v in zip(bars, times):
        ax1.text(b.get_x() + b.get_width() / 2, v + 10, f"{v:.2f} s",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_title("(a) 实机平均 epoch 墙钟时延", pad=6)
    ax1.set_ylabel("epoch 墙钟时延（s）")
    ax1.set_ylim(0, 490)

    csv_path = ROOT / "code/fedflas/fedflas_code/log/cifar10_real_env/compare726.csv"
    accs = {"fedavg": [], "sfl": [], "fedflas": []}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 5 and row[1].strip() == "validation":
                m = row[2].strip()
                if m in accs:
                    accs[m].append(float(row[4]) * 100.0)
    etimes = {"fedavg": 424.4417, "sfl": 242.1603, "fedflas": 98.7711}
    for key, label, color, ls, lw in [
        ("fedavg",  "FedAvg",  "#4C72B0", "--", 1.5),
        ("sfl",     "SFL",     "#55A868", "-.", 1.5),
        ("fedflas", "FedFlas", "#C44E52", "-",  2.1),
    ]:
        ys = accs[key]
        xs = [(i + 1) * etimes[key] / 60.0 for i in range(len(ys))]  # minutes
        ax2.plot(xs, ys, label=label, color=color, linestyle=ls, linewidth=lw,
                 zorder=5 if key == "fedflas" else 3)
    ax2.set_title("(b) 实机测试准确率随训练时间变化", pad=6)
    ax2.set_xlabel("累计训练时间（min）")
    ax2.set_ylabel("测试准确率（%）")
    ax2.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC", framealpha=0.95)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ch3_real_deploy.pdf", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    plot_epoch_latency()
    plot_convergence_loss()
    plot_schedule_bw()
    plot_real_deploy()
    print("Generated all 4 Chapter 3 Chinese vector PDFs in", OUT_DIR)
