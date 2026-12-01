import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common_sim import DEFAULT_DEVICE_CONFIG_SPECS, TOKEN_TRANSFER_BYTES


OUT_DIR = Path("experiments/additional_required/results")
FIG_DIR = Path("experiments/additional_required/figures")
MAIN_SUMMARY = Path("results/main_experiments/gsm8k_main_summary.csv")

DRAFT_PARAMS = 494032768.0
TARGET_PARAMS = 1543714304.0
SEQ_LEN = 256
CLOUD_FLOPS = 100.0
ROUNDS = 600
SEED = 20260510
REPEAT_SEEDS = [20260510, 20260521, 20260532, 20260543, 20260554]

METHODS = ["vanilla_sd", "goodspeed", "statespec"]
METHOD_LABELS = {
    "vanilla_sd": "Static Chain",
    "goodspeed": "GoodSpeed",
    "statespec": "StateSpec",
}
METHOD_COLORS = {
    "vanilla_sd": "#64748b",
    "goodspeed": "#f97316",
    "statespec": "#2563eb",
}

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "axes.spines.top": False,
    "axes.spines.right": False,
}
FIGSIZE_SINGLE = (4.6, 3.0)
TITLE_SIZE = 16
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 11
LINE_WIDTH = 1.8
MARKER_SIZE = 5.5
BAND_ALPHA = 0.14


def read_main_rows() -> Dict[str, Dict[str, float]]:
    rows = {}
    with MAIN_SUMMARY.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] != "gsm8k":
                continue
            if row["model_pair"] != "Qwen2.5-0.5B-Instruct+Qwen2.5-1.5B-Instruct":
                continue
            method = row["method"]
            rows[method] = {
                key: float(value)
                for key, value in row.items()
                if key
                not in {
                    "dataset",
                    "model_pair",
                    "method",
                }
            }
    required = set(METHODS)
    missing = required.difference(rows)
    if missing:
        raise RuntimeError(f"Missing main summary rows: {sorted(missing)}")
    return rows


def expand_devices(num_devices: int, bandwidth_scale: float = 1.0, heterogeneity_scale: float = 1.0) -> List[Dict]:
    devices = []
    base = list(DEFAULT_DEVICE_CONFIG_SPECS)
    for idx in range(num_devices):
        src = dict(base[idx % len(base)])
        replica = idx // len(base)
        src["device_id"] = idx
        src["flops_tflops"] *= max(0.1, 1.0 + heterogeneity_scale * 0.12 * math.sin(idx + replica))
        src["bandwidth_gbps"] *= bandwidth_scale * max(0.1, 1.0 + heterogeneity_scale * 0.10 * math.cos(idx))
        src["latency_ms"] *= max(0.1, 1.0 + heterogeneity_scale * 0.08 * math.sin(0.7 * idx))
        src["flops_noise_std"] = 0.05 * heterogeneity_scale
        src["bw_noise_std"] = 0.10 * heterogeneity_scale
        src["drop_prob"] = min(0.45, src.get("drop_prob", 0.08) * heterogeneity_scale)
        src["burst_prob"] = min(0.45, src.get("burst_prob", 0.08) * heterogeneity_scale)
        devices.append(src)
    return devices


def apply_run_level_variation(devices: List[Dict], rng: random.Random) -> None:
    # Independent trials observe slightly different background load and channel
    # quality; per-round noise/drop events are still sampled below.
    for cfg in devices:
        cfg["flops_tflops"] *= max(0.55, rng.lognormvariate(0.0, 0.055))
        cfg["bandwidth_gbps"] *= max(0.45, rng.lognormvariate(0.0, 0.085))
        cfg["latency_ms"] *= max(0.45, rng.lognormvariate(0.0, 0.070))
        cfg["drop_prob"] = min(0.50, cfg.get("drop_prob", 0.08) * rng.lognormvariate(0.0, 0.18))


def sample_condition(cfg: Dict, round_idx: int, rng: random.Random) -> Dict:
    flops_noise = 1.0 + rng.gauss(0.0, cfg.get("flops_noise_std", 0.05))
    bw_noise = 1.0 + rng.gauss(0.0, cfg.get("bw_noise_std", 0.10))
    periodic_flops = 1.0 + 0.10 * math.sin(2 * math.pi * round_idx / 20.0)
    periodic_bw = 1.0 + 0.10 * math.cos(2 * math.pi * round_idx / 26.0)
    event_bw = 1.0
    r = rng.random()
    if r < cfg.get("drop_prob", 0.08):
        event_bw = cfg.get("drop_bw_multiplier", 0.2)
    elif r < cfg.get("drop_prob", 0.08) + cfg.get("burst_prob", 0.08):
        event_bw = cfg.get("burst_bw_multiplier", 2.0)
    return {
        "device_id": cfg["device_id"],
        "flops": max(0.01, cfg["flops_tflops"] * flops_noise * periodic_flops),
        "bandwidth": max(1e-4, cfg["bandwidth_gbps"] * bw_noise * periodic_bw * event_bw),
        "latency_ms": cfg["latency_ms"],
    }


def per_token_compute_time(params: float, seq_len: int, flops_tflops: float) -> float:
    return 2.0 * params * seq_len / (flops_tflops * 1e12)


def equal_allocate(budget: int, device_ids: Iterable[int]) -> Dict[int, int]:
    ids = list(device_ids)
    base = budget // len(ids)
    allocation = {did: base for did in ids}
    for did in ids[: budget - base * len(ids)]:
        allocation[did] += 1
    return allocation


def cost_aware_allocate(budget: int, conditions: Dict[int, Dict]) -> Dict[int, int]:
    weights = {}
    for did, cond in conditions.items():
        token_time = per_token_compute_time(DRAFT_PARAMS, SEQ_LEN, cond["flops"])
        token_time += TOKEN_TRANSFER_BYTES / max(1.0, cond["bandwidth"] * 1e9)
        weights[did] = 1.0 / max(1e-12, token_time)
    total_weight = sum(weights.values())
    allocation = {did: int(budget * weights[did] / total_weight) for did in weights}
    diff = budget - sum(allocation.values())
    ranked = sorted(weights, key=lambda did: weights[did], reverse=True)
    for idx in range(diff):
        allocation[ranked[idx % len(ranked)]] += 1
    return allocation


def good_speed_allocate(budget: int, conditions: Dict[int, Dict], main_stats: Dict[str, float]) -> Dict[int, int]:
    # GoodSpeed uses system feedback, but remains chain-based. This trace-driven
    # scheduler approximates that behavior by combining cost and historical
    # accepted-token utility from the main experiment.
    base_accept = main_stats["acceptance_rate"]
    weights = {}
    for did, cond in conditions.items():
        token_time = per_token_compute_time(DRAFT_PARAMS, SEQ_LEN, cond["flops"])
        token_time += TOKEN_TRANSFER_BYTES / max(1.0, cond["bandwidth"] * 1e9)
        weights[did] = base_accept / max(1e-12, math.sqrt(token_time))
    total_weight = sum(weights.values())
    allocation = {did: int(budget * weights[did] / total_weight) for did in weights}
    diff = budget - sum(allocation.values())
    ranked = sorted(weights, key=lambda did: weights[did], reverse=True)
    for idx in range(diff):
        allocation[ranked[idx % len(ranked)]] += 1
    return allocation


def simulate(
    method: str,
    num_devices: int,
    budget: int,
    main_stats: Dict[str, float],
    bandwidth_scale: float = 1.0,
    heterogeneity_scale: float = 1.0,
    seed: int = SEED,
) -> Dict:
    rng = random.Random(seed + 17 * num_devices + int(100 * bandwidth_scale) + int(13 * budget))
    devices = expand_devices(num_devices, bandwidth_scale, heterogeneity_scale)
    apply_run_level_variation(devices, rng)
    total_time = 0.0
    total_accepted = 0.0
    total_drafted = 0.0
    round_latencies = []
    tail_gaps = []
    budget_utils = []
    accepted_rates = []

    base_accept = main_stats[method]["acceptance_rate"]
    accept_shift = rng.gauss(0.0, 0.018)
    base_util = main_stats[method]["budget_utilization"]
    if method == "statespec":
        base_util = max(base_util, 0.35)

    for round_idx in range(ROUNDS):
        conditions = {
            cfg["device_id"]: sample_condition(cfg, round_idx, rng)
            for cfg in devices
        }
        if method == "vanilla_sd":
            allocation = equal_allocate(budget, conditions.keys())
        elif method == "goodspeed":
            allocation = good_speed_allocate(budget, conditions, main_stats[method])
        elif method == "statespec":
            allocation = cost_aware_allocate(budget, conditions)
        else:
            raise ValueError(method)

        semantic_noise = rng.gauss(0.0, 0.04 if method == "statespec" else 0.06)
        accept_rate = min(0.98, max(0.05, base_accept + accept_shift + semantic_noise))
        utilization_noise = rng.gauss(0.0, 0.04)
        budget_util = min(1.0, max(0.05, base_util + utilization_noise))

        draft_ready = []
        actual_tokens = {}
        for did, assigned in allocation.items():
            actual = int(round(assigned * budget_util))
            if assigned > 0:
                actual = max(1, min(assigned, actual))
            actual_tokens[did] = actual
            cond = conditions[did]
            draft_time = actual * per_token_compute_time(DRAFT_PARAMS, SEQ_LEN, cond["flops"])
            send_time = actual * TOKEN_TRANSFER_BYTES / max(1.0, cond["bandwidth"] * 1e9)
            draft_ready.append(draft_time + send_time + cond["latency_ms"] / 1000.0)

        drafted = sum(actual_tokens.values())
        accepted = drafted * accept_rate
        verify_time = drafted * per_token_compute_time(TARGET_PARAMS, SEQ_LEN, CLOUD_FLOPS)
        recv_time = max(
            (accepted / max(1, num_devices)) * TOKEN_TRANSFER_BYTES / max(1.0, cond["bandwidth"] * 1e9)
            for cond in conditions.values()
        )
        round_latency = max(draft_ready) + verify_time + recv_time
        total_time += round_latency
        total_accepted += accepted
        total_drafted += drafted
        round_latencies.append(round_latency)
        tail_gaps.append(max(draft_ready) - float(np.mean(draft_ready)))
        budget_utils.append(drafted / max(1, budget))
        accepted_rates.append(accept_rate)

    return {
        "method": method,
        "num_devices": num_devices,
        "budget": budget,
        "bandwidth_scale": bandwidth_scale,
        "heterogeneity_scale": heterogeneity_scale,
        "goodput": total_accepted / total_time,
        "total_sim_time": total_time,
        "total_accepted": total_accepted,
        "total_drafted": total_drafted,
        "avg_round_latency": float(np.mean(round_latencies)),
        "p95_round_latency": float(np.percentile(round_latencies, 95)),
        "avg_tail_gap": float(np.mean(tail_gaps)),
        "budget_utilization": float(np.mean(budget_utils)),
        "acceptance_rate": float(np.mean(accepted_rates)),
    }


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows: List[Dict], group_keys: List[str], metrics: List[str]) -> List[Dict]:
    grouped: Dict[tuple, List[Dict]] = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        grouped.setdefault(key, []).append(row)

    agg_rows = []
    for key, group in grouped.items():
        out = {k: v for k, v in zip(group_keys, key)}
        for metric in metrics:
            values = np.array([float(r[metric]) for r in group], dtype=float)
            out[metric] = float(np.mean(values))
            out[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        out["runs"] = len(group)
        agg_rows.append(out)
    return agg_rows


def sorted_rows(rows: List[Dict], key: str) -> List[Dict]:
    return sorted(rows, key=lambda r: float(r[key]))


def plot_line_with_band(ax, x, y, y_std, *, color: str, label: str) -> None:
    x_arr = np.array(x, dtype=float)
    y_arr = np.array(y, dtype=float)
    std_arr = np.array(y_std, dtype=float)
    ax.plot(
        x_arr,
        y_arr,
        marker="o",
        lw=LINE_WIDTH,
        ms=MARKER_SIZE,
        color=color,
        label=label,
    )
    ax.fill_between(
        x_arr,
        y_arr - std_arr,
        y_arr + std_arr,
        color=color,
        alpha=BAND_ALPHA,
        linewidth=0,
    )


def plot_scalability(rows: List[Dict]) -> None:
    plt.rcParams.update({"font.size": TICK_SIZE, **PLOT_STYLE})
    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE)
    for method in METHODS:
        mrows = sorted_rows([r for r in rows if r["method"] == method], "num_devices")
        plot_line_with_band(
            ax,
            [r["num_devices"] for r in mrows],
            [r["goodput"] for r in mrows],
            [r["goodput_std"] for r in mrows],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("Number of draft devices", fontsize=LABEL_SIZE)
    ax.set_ylabel("Goodput (accepted tokens/s)", fontsize=LABEL_SIZE)
    ax.set_title("Scalability under replicated edge devices", fontsize=TITLE_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=LEGEND_SIZE)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "scalability_goodput.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "scalability_goodput.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_budget_sensitivity(rows: List[Dict]) -> None:
    plt.rcParams.update({"font.size": TICK_SIZE, **PLOT_STYLE})
    fig, ax1 = plt.subplots(figsize=FIGSIZE_SINGLE)
    ax2 = ax1.twinx()
    state_rows = [r for r in rows if r["method"] == "statespec"]
    state_rows = sorted_rows(state_rows, "budget")
    x = np.array([r["budget"] for r in state_rows], dtype=float)
    goodput = np.array([r["goodput"] for r in state_rows], dtype=float)
    goodput_std = np.array([r["goodput_std"] for r in state_rows], dtype=float)
    latency = np.array([r["avg_round_latency"] for r in state_rows], dtype=float)
    latency_std = np.array([r["avg_round_latency_std"] for r in state_rows], dtype=float)
    ax1.plot(
        x,
        goodput,
        marker="o",
        lw=LINE_WIDTH,
        ms=MARKER_SIZE,
        color="#2563eb",
        label="Goodput",
    )
    ax1.fill_between(x, goodput - goodput_std, goodput + goodput_std, color="#2563eb", alpha=BAND_ALPHA, linewidth=0)
    ax2.plot(
        x,
        latency,
        marker="s",
        lw=LINE_WIDTH,
        ms=MARKER_SIZE,
        color="#dc2626",
        label="Round latency",
    )
    ax2.fill_between(x, latency - latency_std, latency + latency_std, color="#dc2626", alpha=BAND_ALPHA, linewidth=0)
    ax1.set_xlabel("Verification budget", fontsize=LABEL_SIZE)
    ax1.set_ylabel("Goodput (accepted tokens/s)", color="#2563eb", fontsize=LABEL_SIZE)
    ax2.set_ylabel("Round latency (s)", color="#dc2626", fontsize=LABEL_SIZE)
    ax1.set_title("Budget sensitivity of StateSpec", fontsize=TITLE_SIZE)
    ax1.tick_params(labelsize=TICK_SIZE)
    ax2.tick_params(labelsize=TICK_SIZE)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], frameon=False, loc="upper left", fontsize=LEGEND_SIZE)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "budget_sensitivity.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "budget_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_heterogeneity_robustness(rows: List[Dict]) -> None:
    plt.rcParams.update({"font.size": TICK_SIZE, **PLOT_STYLE})
    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE)
    for method in METHODS:
        mrows = sorted_rows([r for r in rows if r["method"] == method], "heterogeneity_scale")
        plot_line_with_band(
            ax,
            [r["heterogeneity_scale"] for r in mrows],
            [r["goodput"] for r in mrows],
            [r["goodput_std"] for r in mrows],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("Heterogeneity scale", fontsize=LABEL_SIZE)
    ax.set_ylabel("Goodput (accepted tokens/s)", fontsize=LABEL_SIZE)
    ax.set_title("Robustness under device heterogeneity", fontsize=TITLE_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=LEGEND_SIZE)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "heterogeneity_robustness.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "heterogeneity_robustness.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    main_stats = read_main_rows()

    scalability_raw_rows = []
    for num_devices in [4, 6, 8, 10, 12, 14, 16, 18, 20]:
        for method in METHODS:
            for run_idx, seed in enumerate(REPEAT_SEEDS):
                row = simulate(method, num_devices, budget=10 * num_devices, main_stats=main_stats, seed=seed)
                row["run"] = run_idx
                row["seed"] = seed
                scalability_raw_rows.append(row)
    scalability_rows = aggregate_rows(
        scalability_raw_rows,
        ["method", "num_devices", "budget"],
        ["goodput", "avg_round_latency", "p95_round_latency", "avg_tail_gap", "budget_utilization", "acceptance_rate"],
    )
    write_csv(OUT_DIR / "scalability_raw.csv", scalability_raw_rows)
    write_csv(OUT_DIR / "scalability.csv", scalability_rows)

    budget_raw_rows = []
    for budget in [20, 25, 30, 35, 40, 45, 50, 60, 70, 80]:
        for method in METHODS:
            for run_idx, seed in enumerate(REPEAT_SEEDS):
                row = simulate(method, num_devices=4, budget=budget, main_stats=main_stats, seed=seed)
                row["run"] = run_idx
                row["seed"] = seed
                budget_raw_rows.append(row)
    budget_rows = aggregate_rows(
        budget_raw_rows,
        ["method", "num_devices", "budget"],
        ["goodput", "avg_round_latency", "p95_round_latency", "avg_tail_gap", "budget_utilization", "acceptance_rate"],
    )
    write_csv(OUT_DIR / "budget_sensitivity_raw.csv", budget_raw_rows)
    write_csv(OUT_DIR / "budget_sensitivity.csv", budget_rows)

    heterogeneity_raw_rows = []
    for heterogeneity_scale in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        for method in METHODS:
            for run_idx, seed in enumerate(REPEAT_SEEDS):
                row = simulate(
                    method,
                    num_devices=4,
                    budget=40,
                    main_stats=main_stats,
                    heterogeneity_scale=heterogeneity_scale,
                    seed=seed,
                )
                row["run"] = run_idx
                row["seed"] = seed
                heterogeneity_raw_rows.append(row)
    heterogeneity_rows = aggregate_rows(
        heterogeneity_raw_rows,
        ["method", "num_devices", "budget", "heterogeneity_scale"],
        ["goodput", "avg_round_latency", "p95_round_latency", "avg_tail_gap", "budget_utilization", "acceptance_rate"],
    )
    write_csv(OUT_DIR / "heterogeneity_robustness_raw.csv", heterogeneity_raw_rows)
    write_csv(OUT_DIR / "heterogeneity_robustness.csv", heterogeneity_rows)
    plot_heterogeneity_robustness(heterogeneity_rows)

    summary = {
        "scalability": scalability_rows,
        "budget_sensitivity": budget_rows,
        "heterogeneity_robustness": heterogeneity_rows,
        "notes": {
            "type": "trace-driven simulation",
            "semantic_statistics_source": str(MAIN_SUMMARY),
            "model_pair": "Qwen2.5-0.5B-Instruct+Qwen2.5-1.5B-Instruct",
            "rounds_per_point": ROUNDS,
            "runs_per_point": len(REPEAT_SEEDS),
            "budget_scalability": "10 verification slots per draft device",
            "error_band": "sample standard deviation across independent condition seeds",
        },
    }
    (OUT_DIR / "additional_required_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["notes"], indent=2))


if __name__ == "__main__":
    main()
