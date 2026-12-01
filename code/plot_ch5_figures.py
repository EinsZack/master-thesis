"""Generate unified-style Chinese vector PDF figures for Chapter 5 (StateSpec).
Data sourced from /root/projects/master-thesis/code/statespec/
"""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

ROOT = Path("/root/projects/master-thesis")
FONT_PATH = ROOT / "latex/fonts/simhei.ttf"
OUT_DIR = ROOT / "latex/content/figures/ch05"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SS = ROOT / "code/statespec"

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
# 1. ch5_ablation.pdf
# ------------------------------------------------------------------
def plot_ablation():
    labels = ["关闭两模块\n(基准)", "仅启用预算调度\n(无树构建)", "仅启用树构建\n(均分预算)", "StateSpec\n(完整方法)"]
    goodput = [1.00, 1.22, 1.34, 1.83]
    latency = [1.00, 0.82, 0.56, 0.41]
    accept  = [1.00, 1.02, 1.16, 1.33]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    style_ax(ax)
    b1 = ax.bar(x - w, goodput, w, label="有效吞吐量 (↑)", color="#4C72B0", edgecolor="white", zorder=3)
    b2 = ax.bar(x,     latency, w, label="总生成时延 (↓)", color="#DD8452", edgecolor="white", zorder=3)
    b3 = ax.bar(x + w, accept,  w, label="接受率 (↑)",     color="#55A868", edgecolor="white", zorder=3)
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, zorder=2)

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.03, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("相对基准归一化比值")
    ax.set_ylim(0, 2.15)
    ax.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ch5_ablation.pdf", bbox_inches="tight")
    plt.close(fig)

# ------------------------------------------------------------------
# 2. ch5_budget.pdf (from budget_sensitivity.csv)
# ------------------------------------------------------------------
def plot_budget():
    rows = list(csv.DictReader(open(SS / "experiments/additional_required/results/budget_sensitivity.csv", encoding="utf-8")))
    methods = [
        ("vanilla_sd", "Vanilla SD", "#4C72B0", "--", "o"),
        ("goodspeed",  "GoodSpeed",  "#DD8452", "-.", "s"),
        ("statespec",  "StateSpec",  "#C44E52", "-",  "*"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1))
    for ax in (ax1, ax2):
        style_ax(ax)

    handles = None
    for mkey, label, color, ls, mk in methods:
        sub = sorted([r for r in rows if r["method"] == mkey], key=lambda r: int(r["budget"]))
        xs = [int(r["budget"]) for r in sub]
        gp = np.array([float(r["goodput"]) for r in sub])
        gp_s = np.array([float(r["goodput_std"]) for r in sub])
        lt = np.array([float(r["avg_round_latency"]) for r in sub])
        lt_s = np.array([float(r["avg_round_latency_std"]) for r in sub])
        ms = 7.0 if mkey == "statespec" else 4.5
        lw = 2.0 if mkey == "statespec" else 1.5
        ax1.plot(xs, gp, label=label, color=color, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, zorder=4)
        ax1.fill_between(xs, gp - gp_s, gp + gp_s, color=color, alpha=0.14, zorder=2)
        ax2.plot(xs, lt, label=label, color=color, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, zorder=4)
        ax2.fill_between(xs, lt - lt_s, lt + lt_s, color=color, alpha=0.14, zorder=2)

    ax1.set_title("(a) 有效吞吐量随总预算变化", pad=6)
    ax1.set_xlabel("每轮总验证预算（节点数）")
    ax1.set_ylabel("有效吞吐量（tok/s）")
    ax2.set_title("(b) 平均轮次时延随总预算变化", pad=6)
    ax2.set_xlabel("每轮总验证预算（节点数）")
    ax2.set_ylabel("平均轮次时延（s）")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT_DIR / "ch5_budget.pdf", bbox_inches="tight")
    plt.close(fig)

# ------------------------------------------------------------------
# 3. ch5_network_goodput.pdf & ch5_network_latency.pdf
# ------------------------------------------------------------------
def plot_network():
    rows = list(csv.DictReader(open(SS / "v3PaperPic/fig5_network/results/network_summary.csv", encoding="utf-8")))
    methods = [
        ("static_chain", "Vanilla SD", "#4C72B0", "--", "o"),
        ("dssd",         "DSSD",       "#55A868", ":",  "^"),
        ("goodspeed",    "GoodSpeed",  "#DD8452", "-.", "s"),
        ("statespec",    "StateSpec",  "#C44E52", "-",  "*"),
    ]
    for metric, ci_col, ylabel, fname in [
        ("goodput", "goodput_ci95", "有效吞吐量（tok/s）", "ch5_network_goodput.pdf"),
        ("avg_round_latency", "avg_round_latency_ci95", "平均轮次时延（s）", "ch5_network_latency.pdf"),
    ]:
        fig, ax = plt.subplots(figsize=(4.2, 3.1))
        style_ax(ax)
        for mkey, label, color, ls, mk in methods:
            sub = sorted([r for r in rows if r["method"] == mkey], key=lambda r: float(r["network_latency_scale"]))
            if not sub:
                continue
            xs = [float(r["network_latency_scale"]) for r in sub]
            ys = np.array([float(r[metric]) for r in sub])
            ci = np.array([float(r[ci_col]) for r in sub])
            ms = 6.5 if mkey == "statespec" else 4.0
            lw = 2.0 if mkey == "statespec" else 1.4
            ax.plot(xs, ys, label=label, color=color, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, zorder=4)
            ax.fill_between(xs, ys - ci, ys + ci, color=color, alpha=0.14, zorder=2)
        ax.set_xlabel("固定网络时延倍数")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", frameon=True, edgecolor="#CCCCCC", framealpha=0.95)
        fig.tight_layout()
        fig.savefig(OUT_DIR / fname, bbox_inches="tight")
        plt.close(fig)

# ------------------------------------------------------------------
# 4. ch5_straggler_goodput.pdf & ch5_straggler_tail_gap.pdf
# ------------------------------------------------------------------
def plot_straggler():
    rows = list(csv.DictReader(open(SS / "v3PaperPic/fig6_straggler/results/straggler_summary.csv", encoding="utf-8")))
    methods = [
        ("static_chain", "Vanilla SD",        "#4C72B0", "--", "o"),
        ("goodspeed",    "GoodSpeed",         "#DD8452", "-.", "s"),
        ("equal_tree",   "Equal-Budget Tree", "#55A868", ":",  "^"),
        ("statespec",    "StateSpec",         "#C44E52", "-",  "*"),
    ]
    for metric, ci_col, ylabel, fname in [
        ("goodput", "goodput_ci95", "有效吞吐量（tok/s）", "ch5_straggler_goodput.pdf"),
        ("avg_ready_tail_gap", "avg_ready_tail_gap_ci95", "准备时间尾部差距（s）", "ch5_straggler_tail_gap.pdf"),
    ]:
        fig, ax = plt.subplots(figsize=(4.2, 3.1))
        style_ax(ax)
        for mkey, label, color, ls, mk in methods:
            sub = sorted([r for r in rows if r["method"] == mkey], key=lambda r: float(r["straggler_scale"]))
            if not sub:
                continue
            xs = [float(r["straggler_scale"]) for r in sub]
            ys = np.array([float(r[metric]) for r in sub])
            ci = np.array([float(r[ci_col]) for r in sub])
            ms = 6.5 if mkey == "statespec" else 4.0
            lw = 2.0 if mkey == "statespec" else 1.4
            ax.plot(xs, ys, label=label, color=color, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, zorder=4)
            ax.fill_between(xs, ys - ci, ys + ci, color=color, alpha=0.14, zorder=2)
        ax.set_xlabel("慢设备压力倍数")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", frameon=True, edgecolor="#CCCCCC", framealpha=0.95)
        fig.tight_layout()
        fig.savefig(OUT_DIR / fname, bbox_inches="tight")
        plt.close(fig)

# ------------------------------------------------------------------
# 5. ch5_scorer.pdf (reliability diagram + positive/negative distribution)
# ------------------------------------------------------------------
def plot_scorer():
    bins = list(csv.DictReader(open(SS / "v3PaperPic/scorer_calibration/results/calibration_bins.csv", encoding="utf-8")))
    summary = json.load(open(SS / "v3PaperPic/scorer_calibration/results/calibration_summary.json", encoding="utf-8"))
    preds = [json.loads(line) for line in open(SS / "v3PaperPic/scorer_calibration/results/heldout_predictions.jsonl", encoding="utf-8") if line.strip()]

    # Analytic inverse correction p = q / (2 - q)
    def corr(q): return q / (2.0 - q)
    pos_p = [corr(r["score"]) for r in preds if r["label"] == 1]
    neg_p = [corr(r["score"]) for r in preds if r["label"] == 0]

    mean_pred = [float(b["mean_predicted_score"]) for b in bins]
    emp_acc   = [float(b["empirical_acceptance"]) for b in bins]
    m = summary["metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1))
    style_ax(ax1)
    style_ax(ax2)

    ax1.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1.1, label="理想校准线", zorder=2)
    ax1.plot(mean_pred, emp_acc, color="#C44E52", marker="o", markersize=5.0, linewidth=1.8, label="等频十分箱经验曲线", zorder=4)
    ax1.text(0.05, 0.80,
             f"AUROC = {m["auroc"]:.4f}\nECE = {m["ece_equal_frequency_10_bins"]:.4f}\nBrier = {m["brier_score"]:.4f}",
             fontsize=8.2, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CCCCCC", alpha=0.95))
    ax1.set_title("(a) 校正后概率校准曲线", pad=6)
    ax1.set_xlabel("平均预测接受概率")
    ax1.set_ylabel("经验接受频率")
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0, 1.02)
    ax1.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC", framealpha=0.95)

    ax2.hist(neg_p, bins=20, range=(0, 1), density=True, alpha=0.55, color="#4C72B0", label=f"未接受节点 (均值 {m["mean_score_negative"]:.2f})", zorder=3)
    ax2.hist(pos_p, bins=20, range=(0, 1), density=True, alpha=0.55, color="#C44E52", label=f"被接受节点 (均值 {m["mean_score_positive"]:.2f})", zorder=3)
    ax2.set_title("(b) 留出集正负样本概率分布", pad=6)
    ax2.set_xlabel("校正后预测接受概率")
    ax2.set_ylabel("概率密度")
    ax2.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC", framealpha=0.95)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ch5_scorer.pdf", bbox_inches="tight")
    plt.close(fig)

# ------------------------------------------------------------------
# 6. ch5_scalability.pdf (fixed budget=40 vs proportional budget=10*K)
# ------------------------------------------------------------------
def plot_scalability():
    rows = list(csv.DictReader(open(SS / "v3PaperPic/fig7_scalability/results/scalability_summary.csv", encoding="utf-8")))
    methods = [
        ("static_chain", "Vanilla SD", "#4C72B0", "--", "o"),
        ("goodspeed",    "GoodSpeed",  "#DD8452", "-.", "s"),
        ("statespec",    "StateSpec",  "#C44E52", "-",  "*"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1))
    for ax, mode, title in [
        (ax1, "proportional", "(a) 按设备数比例扩展总预算（10K）"),
        (ax2, "fixed",        "(b) 固定总验证预算（40 节点/轮）"),
    ]:
        style_ax(ax)
        for mkey, label, color, ls, mk in methods:
            sub = sorted([r for r in rows if r["method"] == mkey and r["budget_regime"] == mode],
                         key=lambda r: int(r["num_devices"]))
            if not sub:
                continue
            xs = [int(r["num_devices"]) for r in sub]
            ys = np.array([float(r["goodput"]) for r in sub])
            ci = np.array([float(r["goodput_ci95"]) for r in sub])
            ms = 6.5 if mkey == "statespec" else 4.0
            lw = 2.0 if mkey == "statespec" else 1.4
            ax.plot(xs, ys, label=label, color=color, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, zorder=4)
            ax.fill_between(xs, ys - ci, ys + ci, color=color, alpha=0.14, zorder=2)
        ax.set_title(title, pad=6)
        ax.set_xlabel("参与草稿设备数量 K")
        ax.set_ylabel("系统有效吞吐量（tok/s）")
        ax.set_xticks([4, 8, 12, 16, 20])

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT_DIR / "ch5_scalability.pdf", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    plot_ablation()
    plot_budget()
    plot_network()
    plot_straggler()
    plot_scorer()
    plot_scalability()
    print("Generated all Chapter 5 Chinese vector PDFs in", OUT_DIR)
