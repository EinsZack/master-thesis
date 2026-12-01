"""
DSSD baseline rewritten under the local edge-cloud simulation framework.

Paper / code inspiration:
- DSSD: Efficient Edge-Device LLM Deployment and Collaborative Inference via
  Distributed Split Speculative Decoding
- Original code: https://github.com/JasonNing96/DSSD-Efficient-Edge-Computing

This implementation keeps only the core DSSD idea and rewrites it to match the
current repo's simulation style:
- one device-side draft model
- one edge-side target model
- fixed speculative step gamma
- device uploads drafted tokens + q_i values only
- edge verifies with p_i / q_i
- on rejection, edge sends only P_j back for device-side resampling

To stay comparable with the local simulator:
- the strongest draft device from DEVICE_CONFIGS is used as the single device
- dynamic per-round device conditions are sampled
- metrics follow the edge_cloud_xx.py style as much as possible
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common_sim import (  # noqa: E402
    TOKEN_TRANSFER_BYTES,
    append_jsonl,
    build_experiment_record,
    load_grouped_samples,
    summarize_sync_round_component_times,
)
from edge_cloud_baseline_static_chain import (  # noqa: E402
    DEVICE_CONFIGS,
    DeviceSimConfig,
    DynamicConditionSimulator,
    PerDeviceConditions,
    compute_t_draft,
    compute_t_verify,
    device,
    draft_model_path,
    draft_model,
    infer_model_param_count,
    target_model_path,
    target_model,
    tokenizer,
)


@dataclass
class DSSDDeviceState:
    device_id: int
    prompt_text: str
    generated_ids: torch.Tensor
    steps: int = 0
    finished: bool = False

    total_drafted: int = 0
    total_accepted: int = 0
    loop_counts: int = 0
    gamma_history: List[int] = field(default_factory=list)
    round_t_draft: float = 0.0
    round_t_up: float = 0.0
    round_t_down: float = 0.0
    cumulative_sim_time: float = 0.0
    cumulative_draft_time: float = 0.0
    cumulative_up_time: float = 0.0
    cumulative_down_time: float = 0.0


@dataclass
class DSSDRoundState:
    round_idx: int
    gamma: int
    drafted_tokens: int
    accepted_tokens: int
    rejected: bool
    reject_position: int
    uploaded_bytes: int
    downloaded_bytes: int
    condition: PerDeviceConditions
    t_draft: float
    t_up: float
    t_verify: float
    t_down: float
    t_round_total: float
    goodput: float


def strongest_device_config(device_configs: Sequence[DeviceSimConfig]) -> DeviceSimConfig:
    return max(
        device_configs,
        key=lambda cfg: (cfg.flops_tflops, cfg.bandwidth_gbps, -cfg.latency_ms),
    )


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_k: int = 10,
    top_p: float = 0.0,
) -> torch.Tensor:
    if temperature <= 0:
        temperature = 1e-6

    scaled = logits / temperature

    if top_k > 0 and top_k < scaled.shape[-1]:
        values, _ = torch.topk(scaled, k=top_k, dim=-1)
        threshold = values[..., -1, None]
        scaled = torch.where(
            scaled < threshold,
            torch.full_like(scaled, float("-inf")),
            scaled,
        )

    probs = F.softmax(scaled, dim=-1)

    if top_p > 0.0 and top_p < 1.0:
        sorted_probs, sorted_ids = torch.sort(probs, descending=True, dim=-1)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        mask = cumsum > top_p
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_probs = torch.where(mask, torch.zeros_like(sorted_probs), sorted_probs)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        sampled = torch.multinomial(sorted_probs, 1)
        return sorted_ids.gather(-1, sampled)

    return torch.multinomial(probs, 1)


def comm_time_bytes(
    num_bytes: int,
    effective_bandwidth_gbps: float,
    latency_ms: float,
) -> float:
    return num_bytes / max(1.0, effective_bandwidth_gbps * 1e9) + latency_ms / 1000.0


def draft_dssd(
    model,
    prefix: torch.Tensor,
    gamma: int,
    temperature: float,
    top_k: int,
    top_p: float,
) -> Tuple[torch.Tensor, List[float], torch.Tensor, int]:
    x = prefix.to(device)
    q_probs = []
    q_values = []
    drafted_token_ids: List[int] = []

    with torch.no_grad():
        for _ in range(gamma):
            logits = model(x).logits
            q_dist = F.softmax(logits[0, -1].float() / max(temperature, 1e-6), dim=-1).cpu()
            q_probs.append(q_dist)

            next_tok = sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            token_id = next_tok.item()
            drafted_token_ids.append(token_id)
            q_values.append(q_dist[token_id].item())
            x = torch.cat((x, next_tok.to(x.device)), dim=1)

            if token_id == tokenizer.eos_token_id:
                break

    q_prob_tensor = torch.stack(q_probs, dim=0) if q_probs else torch.empty(0)
    actual_gamma = len(drafted_token_ids)
    upload_bytes = int(actual_gamma * TOKEN_TRANSFER_BYTES)
    return x, q_values, q_prob_tensor, upload_bytes


def verify_dssd(
    model,
    x_draft: torch.Tensor,
    q_values: List[float],
    gamma: int,
    temperature: float,
) -> Tuple[int, int, Optional[torch.Tensor], Optional[torch.Tensor], int, int]:
    correct_num = 0
    reject_num = 0
    prefix_len = x_draft.size(1) - gamma

    with torch.no_grad():
        p_all = model(x_draft.to(device)).logits.cpu()
    p_logits = p_all[0, prefix_len - 1 : prefix_len + gamma, :]
    p_probs = F.softmax(p_logits / max(temperature, 1e-6), dim=-1)

    flag = 1
    j = 1
    pj = None
    xj = None

    for i in range(gamma):
        tok_id = int(x_draft[0, prefix_len + i].item())
        q_i = max(q_values[i], 1e-12)
        p_i = p_probs[i, tok_id].item()

        if random.random() > min(1.0, p_i / q_i):
            flag = 0
            j = i + 1
            pj = p_probs[i]
            reject_num += 1
            break
        correct_num += 1

    if flag == 1:
        j = gamma + 1
        xj = torch.multinomial(p_probs[gamma], 1).unsqueeze(0)

    return j, flag, pj, xj, correct_num, reject_num


def resample_dssd(j: int, pj: torch.Tensor, q_probs: torch.Tensor) -> torch.Tensor:
    q_j = q_probs[j - 1]
    if q_j.shape[-1] < pj.shape[-1]:
        q_j = F.pad(q_j, (0, pj.shape[-1] - q_j.shape[-1]))
    elif q_j.shape[-1] > pj.shape[-1]:
        q_j = q_j[: pj.shape[-1]]
    diff = (pj - q_j).clamp(min=0)
    total = diff.sum()
    if total <= 0:
        diff = pj
        total = diff.sum()
    diff = diff / max(total.item(), 1e-12)
    return torch.multinomial(diff, 1).unsqueeze(0)


def edge_cloud_dssd_decode(
    prompt_text: str,
    target_model,
    draft_model,
    tokenizer,
    draft_device_config: DeviceSimConfig,
    edge_flops: float = 100.0,
    draft_model_params: Optional[float] = None,
    target_model_params: Optional[float] = None,
    gamma: int = 4,
    max_new_tokens: int = 128,
    condition_seed: Optional[int] = None,
    temperature: float = 0.7,
    top_k: int = 10,
    top_p: float = 0.0,
    verbose: bool = True,
) -> Tuple[List[DSSDRoundState], Dict, Dict]:
    if draft_model_params is None:
        draft_model_params = infer_model_param_count(draft_model)
    if target_model_params is None:
        target_model_params = infer_model_param_count(target_model)

    state = DSSDDeviceState(
        device_id=draft_device_config.device_id,
        prompt_text=prompt_text,
        generated_ids=tokenizer.encode(prompt_text, return_tensors="pt").to(device),
    )
    simulator = DynamicConditionSimulator([draft_device_config], seed=condition_seed)

    if verbose:
        print(
            f"\n--- DSSD baseline (single device d{state.device_id}) ---\n"
            f"gamma={gamma}  edge_flops={edge_flops} TFLOPS  "
            f"temperature={temperature} top_k={top_k} top_p={top_p}"
        )

    sim_rounds: List[DSSDRoundState] = []
    total_sim_time = 0.0
    total_verify_calls = 0
    total_comm_delay = 0.0
    total_uploaded_bytes = 0
    total_downloaded_bytes = 0
    wall_start = time.time()
    round_idx = 0

    while not state.finished and state.steps < max_new_tokens:
        remaining_tokens = max_new_tokens - state.steps
        current_gamma = min(gamma, remaining_tokens)
        if current_gamma <= 0:
            break

        state.loop_counts += 1
        state.gamma_history.append(current_gamma)

        condition = simulator.sample_round_conditions(round_idx)[state.device_id]
        prefix = state.generated_ids
        prefix_len = prefix.shape[1]

        t0 = time.time()
        x_draft, q_values, q_probs, upload_bytes = draft_dssd(
            draft_model,
            prefix,
            current_gamma,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        actual_gamma = len(q_values)
        t_slm_wall = time.time() - t0
        total_uploaded_bytes += upload_bytes
        state.total_drafted += actual_gamma

        t_draft = compute_t_draft(
            actual_gamma,
            draft_model_params,
            prefix_len,
            condition.effective_flops,
        )
        t_up = comm_time_bytes(
            upload_bytes,
            condition.effective_bandwidth,
            condition.latency_ms,
        )
        total_comm_delay += t_up

        t1 = time.time()
        j, flag, pj, xj, correct_num, reject_num = verify_dssd(
            target_model,
            x_draft,
            q_values,
            actual_gamma,
            temperature=temperature,
        )
        _ = time.time() - t1
        total_verify_calls += 1

        t_verify = compute_t_verify(
            target_model_params,
            actual_gamma,
            x_draft.shape[1],
            edge_flops,
        )

        if flag == 1:
            accepted_count = correct_num
            new_prefix = torch.cat([x_draft, xj.to(device)], dim=1)
            if new_prefix.shape[1] > prefix_len + remaining_tokens:
                new_prefix = new_prefix[:, : prefix_len + remaining_tokens]
            download_tokens = 2
        else:
            accepted_count = correct_num
            xj_prime = resample_dssd(j, pj, q_probs)
            x_draft[:, prefix_len + j - 1] = xj_prime.to(x_draft.device)
            new_prefix = torch.cat([prefix, x_draft[:, prefix_len : prefix_len + j]], dim=1)
            if new_prefix.shape[1] > prefix_len + remaining_tokens:
                new_prefix = new_prefix[:, : prefix_len + remaining_tokens]
            download_tokens = max(1, j)

        download_bytes = int(download_tokens * TOKEN_TRANSFER_BYTES)

        t_down = comm_time_bytes(
            download_bytes,
            condition.effective_bandwidth,
            condition.latency_ms,
        )
        total_comm_delay += t_down
        total_downloaded_bytes += download_bytes

        state.generated_ids = new_prefix
        generated_this_round = new_prefix.shape[1] - prefix_len
        state.steps += generated_this_round
        state.total_accepted += accepted_count
        if (
            generated_this_round <= 0
            or new_prefix[0, -1].item() == tokenizer.eos_token_id
            or state.steps >= max_new_tokens
        ):
            state.finished = True

        t_round = t_draft + t_up + t_verify + t_down
        total_sim_time += t_round
        state.round_t_draft = t_draft
        state.round_t_up = t_up
        state.round_t_down = t_down
        state.cumulative_sim_time += t_round
        state.cumulative_draft_time += t_draft
        state.cumulative_up_time += t_up
        state.cumulative_down_time += t_down

        round_state = DSSDRoundState(
            round_idx=round_idx,
            gamma=current_gamma,
            drafted_tokens=actual_gamma,
            accepted_tokens=accepted_count,
            rejected=(flag == 0),
            reject_position=(j if flag == 0 else 0),
            uploaded_bytes=upload_bytes,
            downloaded_bytes=download_bytes,
            condition=condition,
            t_draft=t_draft,
            t_up=t_up,
            t_verify=t_verify,
            t_down=t_down,
            t_round_total=t_round,
            goodput=accepted_count / t_round if t_round > 0 else 0.0,
        )
        sim_rounds.append(round_state)

        if verbose:
            print(
                f"Round {round_idx:3d}  "
                f"gamma={current_gamma} drafted={actual_gamma}  "
                f"accepted={accepted_count} reject={flag == 0} j={j if flag == 0 else '-'}  "
                f"up={upload_bytes}B down={download_bytes}B  "
                f"goodput={round_state.goodput:.2f}tok/s  "
                f"t={t_round * 1000:.2f}ms"
            )

        round_idx += 1

    wall_time = time.time() - wall_start
    acceptance_rate = state.total_accepted / state.total_drafted if state.total_drafted > 0 else 0.0
    avg_gamma = sum(state.gamma_history) / len(state.gamma_history) if state.gamma_history else 0.0
    final_text = tokenizer.decode(state.generated_ids[0], skip_special_tokens=True)

    per_device_result = {
        "device_id": state.device_id,
        "prompt_text": state.prompt_text,
        "final_text": final_text,
        "total_time": wall_time,
        "acceptance_rate": acceptance_rate,
        "total_drafted": state.total_drafted,
        "total_accepted": state.total_accepted,
        "avg_gamma": avg_gamma,
        "loop_counts": state.loop_counts,
        "total_sim_time": state.cumulative_sim_time,
        "total_comm_delay": total_comm_delay,
        "total_uploaded_bytes": total_uploaded_bytes,
        "total_downloaded_bytes": total_downloaded_bytes,
        "total_verify_calls": total_verify_calls,
    }

    aggregate = {
        "baseline": "DSSD",
        "draft_device_id": state.device_id,
        "total_rounds": round_idx,
        "wall_time": wall_time,
        "avg_acceptance_rate": acceptance_rate,
        "total_drafted_all": state.total_drafted,
        "total_accepted_all": state.total_accepted,
        "total_target_calls": total_verify_calls,
        "gamma": gamma,
        "avg_gamma": avg_gamma,
        "total_sim_time": total_sim_time,
        "avg_sim_time_per_round": total_sim_time / max(1, round_idx),
        "avg_goodput": state.total_accepted / max(1e-12, total_sim_time),
        "total_comm_delay": total_comm_delay,
        "total_uploaded_bytes": total_uploaded_bytes,
        "total_downloaded_bytes": total_downloaded_bytes,
        "edge_flops": edge_flops,
    }

    if verbose:
        print("\n" + "=" * 80)
        print("DSSD aggregate metrics")
        print("=" * 80)
        print(
            f"rounds={aggregate['total_rounds']}  "
            f"sim_time={aggregate['total_sim_time']:.3f}s  "
            f"avg_goodput={aggregate['avg_goodput']:.2f} tok/s"
        )
        print(
            f"acceptance={aggregate['avg_acceptance_rate'] * 100:.2f}%  "
            f"drafted={aggregate['total_drafted_all']}  "
            f"accepted={aggregate['total_accepted_all']}"
        )
        print(
            f"comm_delay={aggregate['total_comm_delay']:.3f}s  "
            f"uploaded={aggregate['total_uploaded_bytes']}B  "
            f"downloaded={aggregate['total_downloaded_bytes']}B"
        )

    return sim_rounds, per_device_result, aggregate


def run_dataset_eval(
    sample_json: str,
    dataset: Optional[str] = None,
    gamma: int = 4,
    edge_flops: float = 100.0,
    max_new_tokens: int = 128,
    condition_seed: int = 42,
    temperature: float = 0.7,
    top_k: int = 10,
    top_p: float = 0.0,
    verbose_per_sample: bool = False,
    output_jsonl: Optional[str] = None,
) -> None:
    strongest_cfg = strongest_device_config(DEVICE_CONFIGS)
    meta, groups = load_grouped_samples(sample_json, len(DEVICE_CONFIGS), dataset)
    dataset_name = dataset or meta.get("dataset") or meta.get("source", "unknown")
    prompts: List[str] = []
    source_indices: List[int] = []
    for group in groups:
        for item in group:
            prompts.append(item["question"])
            source_indices.append(item["idx"])

    print("=" * 80)
    print("[DSSD] GSM8K single-device edge-cloud evaluation")
    print(f"  sample file: {sample_json}")
    print(f"  dataset: {dataset_name}")
    print(f"  draft device: d{strongest_cfg.device_id}")
    print(f"  total samples={len(prompts)}  gamma={gamma}  max_new_tokens={max_new_tokens}")
    print("=" * 80)

    all_rounds: List[DSSDRoundState] = []
    per_sample_acceptance: List[float] = []
    per_sample_sim_time: List[float] = []
    total_wall_start = time.time()

    for sample_idx, prompt in enumerate(prompts):
        print("\n" + "-" * 70)
        print(f"[sample {sample_idx + 1:>2}/{len(prompts)}] source idx: {source_indices[sample_idx]}")
        suffix = "..." if len(prompt) > 80 else ""
        print(f"  prompt: {prompt[:80]}{suffix}")

        sim_rounds, result, aggregate = edge_cloud_dssd_decode(
            prompt_text=prompt,
            target_model=target_model,
            draft_model=draft_model,
            tokenizer=tokenizer,
            draft_device_config=strongest_cfg,
            edge_flops=edge_flops,
            draft_model_params=infer_model_param_count(draft_model),
            target_model_params=infer_model_param_count(target_model),
            gamma=gamma,
            max_new_tokens=max_new_tokens,
            condition_seed=condition_seed,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            verbose=verbose_per_sample,
        )

        all_rounds.extend(sim_rounds)
        per_sample_acceptance.append(result["acceptance_rate"])
        per_sample_sim_time.append(result["total_sim_time"])
        print(
            f"  -> rounds={aggregate['total_rounds']}  "
            f"avg_goodput={aggregate['avg_goodput']:.2f}tok/s  "
            f"acceptance={result['acceptance_rate'] * 100:.1f}%"
        )

    total_wall = time.time() - total_wall_start
    overall_acc = sum(per_sample_acceptance) / max(1, len(per_sample_acceptance))
    total_accepted = sum(r.accepted_tokens for r in all_rounds)
    total_sim_time = sum(r.t_round_total for r in all_rounds)
    overall_gp = total_accepted / max(1e-12, total_sim_time)
    total_up = sum(r.uploaded_bytes for r in all_rounds)
    total_down = sum(r.downloaded_bytes for r in all_rounds)
    total_comm = sum(r.t_up + r.t_down for r in all_rounds)

    print("\n" + "=" * 80)
    print("[DSSD] full summary")
    print("=" * 80)
    print(
        f"wall={total_wall:.1f}s  total_samples={len(prompts)}  "
        f"total_sim_rounds={len(all_rounds)}"
    )
    print(f"overall_avg_acceptance: {overall_acc * 100:.2f}%")
    print(f"overall_sim_time:       {total_sim_time:.3f} s")
    print(f"overall_goodput:        {overall_gp:.2f} tok/s")
    print(f"overall_comm_delay:     {total_comm:.3f} s")
    print(f"overall_uploaded:       {total_up} B")
    print(f"overall_downloaded:     {total_down} B")

    total_drafted = sum(r.drafted_tokens for r in all_rounds)
    aggregate_record = {
        "total_rounds": len(all_rounds),
        "wall_time": total_wall,
        "avg_acceptance_rate": overall_acc,
        "total_drafted_all": total_drafted,
        "total_accepted_all": total_accepted,
        "total_target_calls": len(all_rounds),
        "target_token_budget": gamma,
        "draft_model_params": infer_model_param_count(draft_model),
        "target_model_params": infer_model_param_count(target_model),
        "budget_utilization": total_drafted / max(1, len(all_rounds) * gamma),
        "total_sim_time": total_sim_time,
        "avg_sim_time_per_round": total_sim_time / max(1, len(all_rounds)),
        "avg_goodput": overall_gp,
    }
    if all_rounds:
        aggregate_record.update(
            {
                "avg_draft_time_per_round": sum(r.t_draft for r in all_rounds) / len(all_rounds),
                "avg_transmission_time_per_round": sum(
                    r.t_up + r.t_down for r in all_rounds
                )
                / len(all_rounds),
                "avg_verification_time_per_round": sum(r.t_verify for r in all_rounds)
                / len(all_rounds),
            }
        )
    else:
        aggregate_record.update(summarize_sync_round_component_times([]))
    record = build_experiment_record(
        method="dssd",
        dataset=str(dataset_name),
        sample_path=sample_json,
        draft_model_path=draft_model_path,
        target_model_path=target_model_path,
        num_draft_devices=1,
        target_token_budget=gamma,
        condition_seed=condition_seed,
        aggregate=aggregate_record,
        extra={
            "gamma": gamma,
            "edge_flops": edge_flops,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
        },
    )
    append_jsonl(output_jsonl, record)


def run_gamma_sweep(
    sample_json: str,
    gammas: Sequence[int],
    edge_flops: float = 100.0,
    max_new_tokens: int = 128,
    condition_seed: int = 42,
    temperature: float = 0.7,
    top_k: int = 10,
    top_p: float = 0.0,
) -> None:
    print("=" * 80)
    print("[DSSD] gamma sweep")
    print("=" * 80)
    for gamma in gammas:
        print(f"\n[gamma={gamma}]")
        run_dataset_eval(
            sample_json=sample_json,
            gamma=gamma,
            edge_flops=edge_flops,
            max_new_tokens=max_new_tokens,
            condition_seed=condition_seed,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            verbose_per_sample=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DSSD baseline rewritten under the local simulation framework"
    )
    parser.add_argument(
        "--sample_json",
        type=str,
        default="./data/gsm8k/sample_100_4d.json",
        help="JSON file generated by sampling.py",
    )
    parser.add_argument("--dataset", type=str, default=None, help="dataset name, e.g. gsm8k or humaneval")
    parser.add_argument("--draft_model_path", type=str, default=draft_model_path, help="local draft model path")
    parser.add_argument("--target_model_path", type=str, default=target_model_path, help="local target model path")
    parser.add_argument("--output_jsonl", type=str, default=None, help="append unified metrics to JSONL")
    parser.add_argument("--gamma", type=int, default=5, help="fixed speculative step length")
    parser.add_argument("--gamma_sweep", type=str, default="", help="comma-separated gamma list")
    parser.add_argument("--edge_flops", type=float, default=100.0, help="edge target FLOPS")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="maximum generated tokens")
    parser.add_argument("--seed", type=int, default=42, help="condition simulation seed")
    parser.add_argument("--temperature", type=float, default=0.7, help="sampling temperature")
    parser.add_argument("--top_k", type=int, default=10, help="top-k sampling")
    parser.add_argument("--top_p", type=float, default=0.0, help="top-p sampling")
    parser.add_argument("--verbose", action="store_true", help="print per-round details")
    args = parser.parse_args()

    if args.gamma_sweep:
        gammas = [int(x) for x in args.gamma_sweep.split(",") if x.strip()]
        run_gamma_sweep(
            sample_json=args.sample_json,
            gammas=gammas,
            edge_flops=args.edge_flops,
            max_new_tokens=args.max_new_tokens,
            condition_seed=args.seed,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
    else:
        run_dataset_eval(
            sample_json=args.sample_json,
            dataset=args.dataset,
            gamma=args.gamma,
            edge_flops=args.edge_flops,
            max_new_tokens=args.max_new_tokens,
            condition_seed=args.seed,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            verbose_per_sample=args.verbose,
            output_jsonl=args.output_jsonl,
        )
