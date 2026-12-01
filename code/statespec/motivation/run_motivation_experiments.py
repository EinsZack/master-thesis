import argparse
import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common_sim import (
    DEFAULT_DEVICE_CONFIG_SPECS,
    TOKEN_TRANSFER_BYTES,
    load_grouped_samples,
    select_torch_device,
)


OUT_DIR = Path("motivation/results")


@dataclass
class DeviceCondition:
    device_id: int
    flops_tflops: float
    bandwidth_gbps: float
    latency_ms: float
    event_type: str


def sample_device_condition(cfg: dict, round_idx: int, rng: random.Random) -> DeviceCondition:
    flops_noise = 1.0 + rng.gauss(0.0, cfg.get("flops_noise_std", 0.05))
    bw_noise = 1.0 + rng.gauss(0.0, cfg.get("bw_noise_std", 0.10))
    periodic_flops = 1.0 + 0.10 * math.sin(2 * math.pi * round_idx / 20.0)
    periodic_bw = 1.0 + 0.10 * math.cos(2 * math.pi * round_idx / 26.0)

    event_type = "normal"
    bw_mult = 1.0
    r = rng.random()
    if r < cfg.get("burst_prob", 0.05):
        event_type = "burst"
        bw_mult = cfg.get("burst_bw_multiplier", 2.0)
    elif r < cfg.get("burst_prob", 0.05) + cfg.get("drop_prob", 0.05):
        event_type = "drop"
        bw_mult = cfg.get("drop_bw_multiplier", 0.2)

    return DeviceCondition(
        device_id=cfg["device_id"],
        flops_tflops=max(0.01, cfg["flops_tflops"] * flops_noise * periodic_flops),
        bandwidth_gbps=max(1e-4, cfg["bandwidth_gbps"] * bw_noise * periodic_bw * bw_mult),
        latency_ms=cfg["latency_ms"],
        event_type=event_type,
    )


def equal_allocate(total_budget: int, device_ids: List[int]) -> Dict[int, int]:
    base = total_budget // len(device_ids)
    result = {did: base for did in device_ids}
    for did in sorted(device_ids)[: total_budget - base * len(device_ids)]:
        result[did] += 1
    return result


def node_cost(cond: DeviceCondition, draft_params: float, seq_len: int) -> float:
    compute = (2.0 * draft_params * seq_len) / (cond.flops_tflops * 1e12)
    transmit = TOKEN_TRANSFER_BYTES / max(1.0, cond.bandwidth_gbps * 1e9)
    return compute + transmit


def state_aware_allocate(
    total_budget: int,
    conditions: Dict[int, DeviceCondition],
    draft_params: float,
    seq_len: int,
) -> Dict[int, int]:
    weights = {
        did: 1.0 / max(1e-12, node_cost(cond, draft_params, seq_len))
        for did, cond in conditions.items()
    }
    total_weight = sum(weights.values())
    raw = {did: int(total_budget * weights[did] / total_weight) for did in weights}
    result = dict(raw)
    diff = total_budget - sum(result.values())
    ranked = sorted(weights, key=lambda did: weights[did], reverse=True)
    idx = 0
    while diff > 0:
        result[ranked[idx % len(ranked)]] += 1
        diff -= 1
        idx += 1
    return result


def ready_time(
    cond: DeviceCondition,
    nodes: int,
    draft_params: float,
    seq_len: int,
) -> float:
    if nodes <= 0:
        return 0.0
    compute = nodes * (2.0 * draft_params * seq_len) / (cond.flops_tflops * 1e12)
    transmit = nodes * TOKEN_TRANSFER_BYTES / max(1.0, cond.bandwidth_gbps * 1e9)
    return compute + transmit + cond.latency_ms / 1000.0


def run_observation_1(args: argparse.Namespace) -> Dict:
    rng = random.Random(args.seed)
    rows = []
    device_ids = [cfg["device_id"] for cfg in DEFAULT_DEVICE_CONFIG_SPECS]
    for round_idx in range(args.obs1_rounds):
        conds = {
            cfg["device_id"]: sample_device_condition(cfg, round_idx, rng)
            for cfg in DEFAULT_DEVICE_CONFIG_SPECS
        }
        equal_budget = equal_allocate(args.budget, device_ids)
        times = {
            did: ready_time(conds[did], equal_budget[did], args.draft_params, args.seq_len)
            for did in device_ids
        }
        max_ready = max(times.values())
        mean_ready = sum(times.values()) / len(times)
        for did in device_ids:
            rows.append(
                {
                    "round": round_idx,
                    "policy": "Equal allocation",
                    "device": did,
                    "allocated_nodes": equal_budget[did],
                    "ready_time_s": times[did],
                    "max_ready_time_s": max_ready,
                    "waiting_time_s": max_ready - times[did],
                    "mean_ready_time_s": mean_ready,
                    "flops_tflops": conds[did].flops_tflops,
                    "bandwidth_gbps": conds[did].bandwidth_gbps,
                    "event_type": conds[did].event_type,
                }
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "obs1_ready_times.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mean_ready = []
    max_ready = []
    mean_wait = []
    for round_idx in range(args.obs1_rounds):
        erows = [r for r in rows if r["round"] == round_idx and r["policy"] == "Equal allocation"]
        max_ready.append(erows[0]["max_ready_time_s"])
        mean_ready.append(erows[0]["mean_ready_time_s"])
        mean_wait.append(sum(r["waiting_time_s"] for r in erows) / len(erows))

    return {
        "csv": str(csv_path),
        "equal_avg_mean_ready_ms": float(np.mean(mean_ready) * 1000),
        "equal_avg_max_ready_ms": float(np.mean(max_ready) * 1000),
        "equal_avg_straggler_gap_ms": float(np.mean(np.array(max_ready) - np.array(mean_ready)) * 1000),
        "equal_avg_per_device_wait_ms": float(np.mean(mean_wait) * 1000),
    }


def build_static_chain(model, generated_ids: torch.Tensor, chain_len: int, eos_token_id: int) -> List[int]:
    tokens = []
    current = generated_ids.clone()
    for _ in range(chain_len):
        out = model(current)
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1)
        token_id = int(next_token.item())
        tokens.append(token_id)
        current = torch.cat([current, next_token.reshape(1, 1)], dim=-1)
        if token_id == eos_token_id:
            break
    return tokens


def verify_static_chain(target_model, generated_ids: torch.Tensor, draft_tokens: List[int]) -> Tuple[int, torch.Tensor]:
    seq = torch.cat(
        [generated_ids[0], torch.tensor(draft_tokens, dtype=torch.long, device=generated_ids.device)]
    ).unsqueeze(0)
    prompt_len = generated_ids.shape[1]
    out = target_model(seq)
    logits = out.logits[0]
    preds = torch.argmax(logits[prompt_len - 1: prompt_len - 1 + len(draft_tokens), :], dim=-1)
    accepted = 0
    for idx, token_id in enumerate(draft_tokens):
        if int(preds[idx].item()) == token_id:
            accepted += 1
        else:
            break
    bonus = torch.argmax(logits[prompt_len - 1 + accepted, :]).reshape(1, 1)
    return accepted, bonus


def trace_static_chain(
    prompt: str,
    tokenizer,
    draft_model,
    target_model,
    chain_len: int,
    max_new_tokens: int,
) -> List[Dict]:
    eos_token_id = tokenizer.eos_token_id
    generated_ids = tokenizer.encode(prompt, return_tensors="pt").to(draft_model.device)
    trace = []
    steps = 0
    with torch.no_grad():
        while steps < max_new_tokens:
            draft_tokens = build_static_chain(draft_model, generated_ids, chain_len, eos_token_id)
            if not draft_tokens:
                break
            accepted, bonus = verify_static_chain(target_model, generated_ids, draft_tokens)
            accepted_tensor = torch.tensor(
                [draft_tokens[:accepted]], dtype=torch.long, device=generated_ids.device
            )
            if accepted > 0:
                generated_ids = torch.cat([generated_ids, accepted_tensor], dim=-1)
            generated_ids = torch.cat([generated_ids, bonus.to(generated_ids.device)], dim=-1)
            trace.append(
                {
                    "round": len(trace),
                    "drafted": len(draft_tokens),
                    "accepted": accepted,
                    "rejected": len(draft_tokens) - accepted,
                    "acceptance_rate": accepted / max(1, len(draft_tokens)),
                    "generated_tokens": steps + accepted + 1,
                }
            )
            steps += accepted + 1
            if int(bonus.item()) == eos_token_id:
                break
    return trace


def run_observation_2(args: argparse.Namespace) -> Dict:
    device = select_torch_device()
    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path, local_files_only=True)
    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft_model_path, torch_dtype=torch.float16, local_files_only=True
    ).to(device)
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model_path, torch_dtype=torch.float16, local_files_only=True
    ).to(device)
    draft_model.eval()
    target_model.eval()

    _, groups = load_grouped_samples(args.sample_json, 4, "gsm8k")
    candidates = []
    for group in groups:
        candidates.extend(group[: max(1, args.obs2_candidates // 4)])
    candidates = candidates[: args.obs2_candidates]

    best = None
    for item in candidates:
        trace = trace_static_chain(
            item["question"],
            tokenizer,
            draft_model,
            target_model,
            args.static_chain_len,
            args.obs2_max_new_tokens,
        )
        if len(trace) < 8:
            continue
        rates = np.array([r["acceptance_rate"] for r in trace])
        score = float(np.std(rates) + 0.15 * (np.max(rates) - np.min(rates)))
        candidate = {"item": item, "trace": trace, "score": score}
        if best is None or score > best["score"]:
            best = candidate

    if best is None:
        raise RuntimeError("No candidate produced a long enough static-chain trace.")

    trace = best["trace"]
    csv_path = OUT_DIR / "obs2_static_chain_acceptance_trace.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["round", "drafted", "accepted", "rejected", "acceptance_rate", "generated_tokens"],
        )
        writer.writeheader()
        writer.writerows(trace)

    rates = np.array([r["acceptance_rate"] for r in trace])

    return {
        "csv": str(csv_path),
        "selected_idx": best["item"]["idx"],
        "rounds": len(trace),
        "mean_acceptance": float(np.mean(rates)),
        "std_acceptance": float(np.std(rates)),
        "min_acceptance": float(np.min(rates)),
        "max_acceptance": float(np.max(rates)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_json", default="data/gsm8k/sample_100_4d.json")
    parser.add_argument("--draft_model_path", default="./model/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--target_model_path", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--draft_params", type=float, default=494032768.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--obs1_rounds", type=int, default=80)
    parser.add_argument("--obs2_candidates", type=int, default=8)
    parser.add_argument("--obs2_max_new_tokens", type=int, default=128)
    parser.add_argument("--static_chain_len", type=int, default=10)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "observation_1": run_observation_1(args),
        "observation_2": run_observation_2(args),
    }
    summary_path = OUT_DIR / "motivation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
