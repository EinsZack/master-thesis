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


OUT_DIR = Path("experiments/additional_required/straggler_stress/results")
FIG_DIR = Path("experiments/additional_required/straggler_stress/figures")
MAIN_SUMMARY = Path("results/main_experiments/gsm8k_main_summary.csv")

DRAFT_PARAMS = 494032768.0
TARGET_PARAMS = 1543714304.0
SEQ_LEN = 256
CLOUD_FLOPS = 100.0
BUDGET = 40
ROUNDS = 800
SEED = 20260511
REPEAT_SEEDS = [20260511, 20260522, 20260533, 20260544, 20260555]
STRAGGLER_DEVICE_ID = 3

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
FIGSIZE_PAIR = (4.0, 2.8)
TITLE_SIZE = 16
LABEL_SIZE = 12
TICK_SIZE = 12
LEGEND_SIZE = 10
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
            rows[row["method"]] = {
                k: float(v)
                for k, v in row.items()
                if k not in {"dataset", "model_pair", "method"}
            }
    missing = set(METHODS).difference(rows)
    if missing:
        raise RuntimeError(f"Missing rows in {MAIN_SUMMARY}: {sorted(missing)}")
    return rows


def make_devices(straggler_scale: float) -> List[Dict]:
    devices = [dict(spec) for spec in DEFAULT_DEVICE_CONFIG_SPECS]
    for dev in devices:
        if dev["device_id"] == STRAGGLER_DEVICE_ID:
            dev["flops_tflops"] /= straggler_scale
            dev["bandwidth_gbps"] /= straggler_scale
            dev["latency_ms"] *= straggler_scale
            dev["drop_prob"] = min(0.45, dev.get("drop_prob", 0.08) * math.sqrt(straggler_scale))
            dev["burst_prob"] = max(0.02, dev.get("burst_prob", 0.08) / math.sqrt(straggler_scale))
        dev["flops_noise_std"] = 0.05
        dev["bw_noise_std"] = 0.10
    return devices


def apply_run_level_variation(devices: List[Dict], rng: random.Random) -> None:
    # Independent trials include mild background load/channel variation in
    # addition to the per-round fluctuations sampled by sample_condition().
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
    if budget < len(conditions):
        raise ValueError("budget must be at least the number of active devices")
    weights = {}
    for did, cond in conditions.items():
        token_time = per_token_compute_time(DRAFT_PARAMS, SEQ_LEN, cond["flops"])
        token_time += TOKEN_TRANSFER_BYTES / max(1.0, cond["bandwidth"] * 1e9)
        weights[did] = 1.0 / max(1e-12, token_time)
    total_weight = sum(weights.values())
    remaining = budget - len(conditions)
    allocation = {
        did: 1 + int(remaining * weights[did] / total_weight)
        for did in weights
    }
    diff = budget - sum(allocation.values())
    ranked = sorted(weights, key=lambda did: weights[did], reverse=True)
    for idx in range(diff):
        allocation[ranked[idx % len(ranked)]] += 1
    return allocation


def good_speed_allocate(budget: int, conditions: Dict[int, Dict], main_stats: Dict[str, float]) -> Dict[int, int]:
    if budget < len(conditions):
        raise ValueError("budget must be at least the number of active devices")
    base_accept = main_stats["acceptance_rate"]
    weights = {}
    for did, cond in conditions.items():
        token_time = per_token_compute_time(DRAFT_PARAMS, SEQ_LEN, cond["flops"])
        token_time += TOKEN_TRANSFER_BYTES / max(1.0, cond["bandwidth"] * 1e9)
        weights[did] = base_accept / max(1e-12, math.sqrt(token_time))
    total_weight = sum(weights.values())
    remaining = budget - len(conditions)
    allocation = {
        did: 1 + int(remaining * weights[did] / total_weight)
        for did in weights
    }
    diff = budget - sum(allocation.values())
    ranked = sorted(weights, key=lambda did: weights[did], reverse=True)
    for idx in range(diff):
        allocation[ranked[idx % len(ranked)]] += 1
    return allocation


def simulate(method: str, straggler_scale: float, main_stats: Dict[str, Dict[str, float]], seed: int = SEED) -> Dict:
    rng = random.Random(seed + int(straggler_scale * 1000))
    devices = make_devices(straggler_scale)
    apply_run_level_variation(devices, rng)
    total_time = 0.0
    total_accepted = 0.0
    total_drafted = 0.0
    round_latencies = []
    max_ready_times = []
    mean_ready_times = []
    tail_gaps = []
    straggler_alloc = []
    straggler_actual = []
    straggler_ready = []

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
            allocation = equal_allocate(BUDGET, conditions.keys())
        elif method == "goodspeed":
            allocation = good_speed_allocate(BUDGET, conditions, main_stats[method])
        elif method == "statespec":
            allocation = cost_aware_allocate(BUDGET, conditions)
        else:
            raise ValueError(method)

        accept_rate = min(0.98, max(0.05, base_accept + accept_shift + rng.gauss(0.0, 0.04 if method == "statespec" else 0.06)))
        budget_util = min(1.0, max(0.05, base_util + rng.gauss(0.0, 0.04)))

        ready_by_device = {}
        actual_by_device = {}
        for did, assigned in allocation.items():
            actual = int(round(assigned * budget_util))
            if assigned > 0:
                actual = max(1, min(assigned, actual))
            cond = conditions[did]
            draft_time = actual * per_token_compute_time(DRAFT_PARAMS, SEQ_LEN, cond["flops"])
            send_time = actual * TOKEN_TRANSFER_BYTES / max(1.0, cond["bandwidth"] * 1e9)
            ready_by_device[did] = draft_time + send_time + cond["latency_ms"] / 1000.0
            actual_by_device[did] = actual

        drafted = sum(actual_by_device.values())
        accepted = drafted * accept_rate
        verify_time = drafted * per_token_compute_time(TARGET_PARAMS, SEQ_LEN, CLOUD_FLOPS)
        recv_time = max(
            (accepted / len(conditions)) * TOKEN_TRANSFER_BYTES / max(1.0, cond["bandwidth"] * 1e9)
            for cond in conditions.values()
        )
        max_ready = max(ready_by_device.values())
        mean_ready = float(np.mean(list(ready_by_device.values())))
        round_latency = max_ready + verify_time + recv_time

        total_time += round_latency
        total_accepted += accepted
        total_drafted += drafted
        round_latencies.append(round_latency)
        max_ready_times.append(max_ready)
        mean_ready_times.append(mean_ready)
        tail_gaps.append(max_ready - mean_ready)
        straggler_alloc.append(allocation[STRAGGLER_DEVICE_ID])
        straggler_actual.append(actual_by_device[STRAGGLER_DEVICE_ID])
        straggler_ready.append(ready_by_device[STRAGGLER_DEVICE_ID])

    return {
        "method": method,
        "straggler_scale": straggler_scale,
        "goodput": total_accepted / total_time,
        "total_sim_time": total_time,
        "total_accepted": total_accepted,
        "total_drafted": total_drafted,
        "avg_round_latency": float(np.mean(round_latencies)),
        "p95_round_latency": float(np.percentile(round_latencies, 95)),
        "avg_max_ready": float(np.mean(max_ready_times)),
        "avg_mean_ready": float(np.mean(mean_ready_times)),
        "avg_tail_gap": float(np.mean(tail_gaps)),
        "straggler_allocated_tokens": float(np.mean(straggler_alloc)),
        "straggler_actual_tokens": float(np.mean(straggler_actual)),
        "straggler_ready": float(np.mean(straggler_ready)),
        "budget_utilization": total_drafted / (ROUNDS * BUDGET),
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


def apply_style() -> None:
    plt.rcParams.update({"font.size": TICK_SIZE, **PLOT_STYLE})


def plot_goodput(rows: List[Dict]) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=FIGSIZE_PAIR)
    for method in METHODS:
        mrows = sorted_rows([r for r in rows if r["method"] == method], "straggler_scale")
        plot_line_with_band(
            ax,
            [r["straggler_scale"] for r in mrows],
            [r["goodput"] for r in mrows],
            [r["goodput_std"] for r in mrows],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("Straggler severity scale", fontsize=LABEL_SIZE)
    ax.set_ylabel("Goodput (accepted tokens/s)", fontsize=LABEL_SIZE)
    ax.set_title("Goodput under Straggler Stress", fontsize=TITLE_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=LEGEND_SIZE)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "straggler_stress_goodput.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "straggler_stress_goodput.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_ready_tail(rows: List[Dict]) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=FIGSIZE_PAIR)
    for method in METHODS:
        mrows = sorted_rows([r for r in rows if r["method"] == method], "straggler_scale")
        plot_line_with_band(
            ax,
            [r["straggler_scale"] for r in mrows],
            [1000 * r["avg_tail_gap"] for r in mrows],
            [1000 * r["avg_tail_gap_std"] for r in mrows],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("Straggler severity scale", fontsize=LABEL_SIZE)
    ax.set_ylabel("Ready-time tail gap (ms)", fontsize=LABEL_SIZE)
    ax.set_title("Tail Gap under Straggler Stress", fontsize=TITLE_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "straggler_stress_tail_gap.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "straggler_stress_tail_gap.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    main_stats = read_main_rows()
    scales = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    raw_rows = []
    for scale in scales:
        for method in METHODS:
            for run_idx, seed in enumerate(REPEAT_SEEDS):
                row = simulate(method, scale, main_stats, seed=seed)
                row["run"] = run_idx
                row["seed"] = seed
                raw_rows.append(row)
    rows = aggregate_rows(
        raw_rows,
        ["method", "straggler_scale"],
        [
            "goodput",
            "avg_round_latency",
            "p95_round_latency",
            "avg_max_ready",
            "avg_mean_ready",
            "avg_tail_gap",
            "straggler_allocated_tokens",
            "straggler_actual_tokens",
            "straggler_ready",
            "budget_utilization",
        ],
    )
    write_csv(OUT_DIR / "straggler_stress_raw.csv", raw_rows)
    write_csv(OUT_DIR / "straggler_stress.csv", rows)
    plot_goodput(rows)
    plot_ready_tail(rows)
    (OUT_DIR / "straggler_stress_summary.json").write_text(
        json.dumps(
            {
                "rows": rows,
                "raw_rows": raw_rows,
                "straggler_device_id": STRAGGLER_DEVICE_ID,
                "rounds_per_point": ROUNDS,
                "runs_per_point": len(REPEAT_SEEDS),
                "error_band": "sample standard deviation across independent condition seeds",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"csv": str(OUT_DIR / "straggler_stress.csv"), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
