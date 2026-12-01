"""
DSI baseline rewritten under the local edge-cloud simulation framework.

Paper / code inspiration:
- Distributed Speculative Inference (DSI): Speculation Parallelism for
  Provably Faster Lossless Language Model Inference
- Original code: https://github.com/keyboardAnt/distributed-speculative-inference

This implementation preserves the key DSI idea while aligning with the local
simulation framework:
- one draft device (the strongest device in DEVICE_CONFIGS),
- multiple target servers,
- fixed lookahead chain drafting,
- asynchronous "speculation parallelism":
  the draft device keeps generating while different target servers verify
  increasingly longer speculative prefixes in parallel,
- if a target server finds a mismatch, stale speculative work is canceled and
  drafting restarts from the corrected history.

Unlike the original repository's abstract simulator, this file uses the local
draft/target models and the local latency formulas so that its metrics are
directly comparable to the other baselines in this repo.
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common_sim import (  # noqa: E402
    append_jsonl,
    build_experiment_record,
    load_grouped_samples,
)
from edge_cloud_baseline_static_chain import (  # noqa: E402
    DEVICE_CONFIGS,
    DeviceSimConfig,
    DynamicConditionSimulator,
    PerDeviceConditions,
    build_static_draft_chain,
    compute_t_draft,
    compute_t_net_recv,
    compute_t_net_send,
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
class DSIJob:
    job_id: int
    server_id: int
    submit_time: float
    finish_time: float
    base_ids: torch.Tensor
    drafted_tokens: List[int]
    uploaded_tokens: int
    condition: PerDeviceConditions
    t_send: float
    t_verify: float
    t_recv: float
    accepted_tokens: int
    correction_token: Optional[torch.Tensor]
    canceled: bool = False


@dataclass
class DSIChunk:
    finish_time: float
    tokens: List[int]
    condition: PerDeviceConditions
    t_draft: float
    prefix_len: int


@dataclass
class DSITrace:
    round_idx: int
    server_id: int
    drafted_tokens: int
    accepted_tokens: int
    failed: bool
    submit_time: float
    finish_time: float
    condition: PerDeviceConditions
    t_draft_chunk: float
    t_send: float
    t_verify: float
    t_recv: float
    goodput: float


@dataclass
class DSIState:
    device_id: int
    prompt_text: str
    generated_ids: torch.Tensor
    steps: int = 0
    finished: bool = False

    total_drafted: int = 0
    total_accepted: int = 0
    total_target_calls: int = 0
    loop_counts: int = 0
    lookahead_history: List[int] = field(default_factory=list)

    cumulative_sim_time: float = 0.0
    cumulative_draft_time: float = 0.0
    cumulative_send_time: float = 0.0
    cumulative_verify_time: float = 0.0
    cumulative_recv_time: float = 0.0
    canceled_jobs: int = 0


def strongest_device_config(device_configs: Sequence[DeviceSimConfig]) -> DeviceSimConfig:
    return max(
        device_configs,
        key=lambda cfg: (cfg.flops_tflops, cfg.bandwidth_gbps, -cfg.latency_ms),
    )


def verify_chain_against_target(
    target_model,
    base_ids: torch.Tensor,
    drafted_tokens: List[int],
) -> Tuple[int, Optional[torch.Tensor]]:
    if not drafted_tokens:
        return 0, None

    draft_tensor = torch.tensor([drafted_tokens], dtype=torch.long, device=device)
    full_ids = torch.cat([base_ids.to(device), draft_tensor], dim=-1)
    prompt_len = base_ids.shape[1]

    with torch.no_grad():
        output = target_model(full_ids)

    target_preds = torch.argmax(
        output.logits[:, prompt_len - 1 : prompt_len - 1 + len(drafted_tokens), :],
        dim=-1,
    )[0]

    accepted = 0
    for idx, token_id in enumerate(drafted_tokens):
        if token_id == target_preds[idx].item():
            accepted += 1
        else:
            break

    if accepted < len(drafted_tokens):
        correction = torch.argmax(
            output.logits[:, prompt_len - 1 + accepted, :], dim=-1
        ).reshape(1, 1)
        return accepted, correction

    return accepted, None


def schedule_next_chunk(
    now: float,
    base_ids: torch.Tensor,
    drafted_tokens_so_far: List[int],
    lookahead: int,
    remaining_tokens: int,
    condition: PerDeviceConditions,
    draft_model_params: float,
) -> Optional[DSIChunk]:
    if remaining_tokens <= 0:
        return None

    chunk_len = min(lookahead, remaining_tokens)
    if chunk_len <= 0:
        return None

    if drafted_tokens_so_far:
        suffix_tensor = torch.tensor(
            [drafted_tokens_so_far], dtype=torch.long, device=device
        )
        prefix = torch.cat([base_ids.to(device), suffix_tensor], dim=-1)
    else:
        prefix = base_ids.to(device)

    prefix_len = prefix.shape[1]
    chunk_tokens = build_static_draft_chain(
        draft_model,
        prefix,
        chain_length=chunk_len,
        eos_token_id=tokenizer.eos_token_id,
    )
    actual_len = len(chunk_tokens)
    if actual_len <= 0:
        return None

    t_draft = compute_t_draft(
        actual_len,
        draft_model_params,
        prefix_len,
        condition.effective_flops,
    )
    return DSIChunk(
        finish_time=now + t_draft,
        tokens=chunk_tokens,
        condition=condition,
        t_draft=t_draft,
        prefix_len=prefix_len,
    )


def edge_cloud_dsi_decode(
    prompt_text: str,
    target_model,
    draft_model,
    tokenizer,
    draft_device_config: DeviceSimConfig,
    num_target_servers: int = 7,
    lookahead: int = 4,
    edge_flops: float = 100.0,
    draft_model_params: Optional[float] = None,
    target_model_params: Optional[float] = None,
    max_new_tokens: int = 128,
    condition_seed: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[List[DSITrace], Dict, Dict]:
    if draft_model_params is None:
        draft_model_params = infer_model_param_count(draft_model)
    if target_model_params is None:
        target_model_params = infer_model_param_count(target_model)

    state = DSIState(
        device_id=draft_device_config.device_id,
        prompt_text=prompt_text,
        generated_ids=tokenizer.encode(prompt_text, return_tensors="pt").to(device),
    )
    simulator = DynamicConditionSimulator([draft_device_config], seed=condition_seed)

    if verbose:
        print(
            f"\n--- DSI baseline (single draft d{state.device_id}, "
            f"{num_target_servers} target servers) ---\n"
            f"lookahead={lookahead}  edge_flops={edge_flops} TFLOPS"
        )

    traces: List[DSITrace] = []
    current_time = 0.0
    wall_start = time.time()
    chunk_idx = 0
    next_job_id = 0
    next_trace_idx = 0

    # Min-heap of (finish_time, job_id).
    active_heap: List[Tuple[float, int]] = []
    jobs: Dict[int, DSIJob] = {}
    server_available = [0.0 for _ in range(max(1, num_target_servers))]

    epoch_base_ids = state.generated_ids.clone()
    epoch_drafted_tokens: List[int] = []
    best_verified_len = 0
    pending_chunk: Optional[DSIChunk] = None

    def reset_epoch(now: float) -> None:
        nonlocal epoch_base_ids, epoch_drafted_tokens, best_verified_len, pending_chunk
        epoch_base_ids = state.generated_ids.clone()
        epoch_drafted_tokens = []
        best_verified_len = 0
        pending_chunk = None
        for job in jobs.values():
            if not job.canceled and job.finish_time > now:
                job.canceled = True
                state.canceled_jobs += 1
        for idx in range(len(server_available)):
            server_available[idx] = now

    def maybe_finish_from_full_accept() -> None:
        if best_verified_len <= 0:
            return
        if state.steps >= max_new_tokens:
            accepted_tokens = epoch_drafted_tokens[:best_verified_len]
            if accepted_tokens:
                accepted_tensor = torch.tensor(
                    [accepted_tokens], dtype=torch.long, device=device
                )
                state.generated_ids = torch.cat(
                    [epoch_base_ids.to(device), accepted_tensor], dim=-1
                )
            state.finished = True
            return

        if best_verified_len == len(epoch_drafted_tokens):
            accepted_tokens = epoch_drafted_tokens[:best_verified_len]
            if accepted_tokens and accepted_tokens[-1] == tokenizer.eos_token_id:
                accepted_tensor = torch.tensor(
                    [accepted_tokens], dtype=torch.long, device=device
                )
                state.generated_ids = torch.cat(
                    [epoch_base_ids.to(device), accepted_tensor], dim=-1
                )
                state.finished = True

    while not state.finished and state.steps < max_new_tokens:
        if pending_chunk is None:
            remaining = max_new_tokens - state.steps - len(epoch_drafted_tokens)
            if remaining > 0:
                condition = simulator.sample_round_conditions(chunk_idx)[state.device_id]
                pending_chunk = schedule_next_chunk(
                    now=current_time,
                    base_ids=epoch_base_ids,
                    drafted_tokens_so_far=epoch_drafted_tokens,
                    lookahead=lookahead,
                    remaining_tokens=remaining,
                    condition=condition,
                    draft_model_params=draft_model_params,
                )
                if pending_chunk is not None:
                    state.loop_counts += 1
                    state.lookahead_history.append(len(pending_chunk.tokens))
                    chunk_idx += 1

        next_draft_time = pending_chunk.finish_time if pending_chunk is not None else float("inf")
        next_verify_time = active_heap[0][0] if active_heap else float("inf")

        if next_draft_time == float("inf") and next_verify_time == float("inf"):
            break

        if next_draft_time <= next_verify_time:
            current_time = next_draft_time
            chunk = pending_chunk
            pending_chunk = None
            if chunk is None:
                continue

            epoch_drafted_tokens.extend(chunk.tokens)
            state.total_drafted += len(chunk.tokens)
            state.cumulative_draft_time += chunk.t_draft

            drafted_len = len(epoch_drafted_tokens)
            send_time = compute_t_net_send(
                num_paths=1,
                avg_path_len=drafted_len,
                effective_bandwidth=chunk.condition.effective_bandwidth,
                latency_ms=chunk.condition.latency_ms,
            )
            state.cumulative_send_time += send_time

            accepted, correction = verify_chain_against_target(
                target_model,
                epoch_base_ids,
                epoch_drafted_tokens,
            )
            verify_time = compute_t_verify(
                target_model_params,
                drafted_len,
                epoch_base_ids.shape[1] + drafted_len,
                edge_flops,
            )
            recv_tokens = (accepted + 1) if correction is not None else 0
            recv_time = compute_t_net_recv(
                recv_tokens,
                chunk.condition.effective_bandwidth,
            ) if recv_tokens > 0 else 0.0

            server_id = min(range(len(server_available)), key=lambda idx: server_available[idx])
            verify_start = max(current_time + send_time, server_available[server_id])
            finish_time = verify_start + verify_time + recv_time
            server_available[server_id] = finish_time

            job = DSIJob(
                job_id=next_job_id,
                server_id=server_id,
                submit_time=current_time,
                finish_time=finish_time,
                base_ids=epoch_base_ids.clone(),
                drafted_tokens=list(epoch_drafted_tokens),
                uploaded_tokens=drafted_len,
                condition=chunk.condition,
                t_send=send_time,
                t_verify=verify_time,
                t_recv=recv_time,
                accepted_tokens=accepted,
                correction_token=correction,
            )
            jobs[next_job_id] = job
            heapq.heappush(active_heap, (finish_time, next_job_id))
            next_job_id += 1
            state.total_target_calls += 1
        else:
            current_time, job_id = heapq.heappop(active_heap)
            job = jobs[job_id]
            if job.canceled:
                continue

            incremental_accepted = max(0, job.accepted_tokens - best_verified_len)
            if incremental_accepted > 0:
                state.total_accepted += incremental_accepted
                state.steps += incremental_accepted
                best_verified_len = job.accepted_tokens

            state.cumulative_verify_time += job.t_verify
            state.cumulative_recv_time += job.t_recv

            trace = DSITrace(
                round_idx=next_trace_idx,
                server_id=job.server_id,
                drafted_tokens=len(job.drafted_tokens),
                accepted_tokens=job.accepted_tokens,
                failed=(job.correction_token is not None),
                submit_time=job.submit_time,
                finish_time=job.finish_time,
                condition=job.condition,
                t_draft_chunk=0.0,
                t_send=job.t_send,
                t_verify=job.t_verify,
                t_recv=job.t_recv,
                goodput=job.accepted_tokens / max(1e-12, job.finish_time - job.submit_time),
            )
            traces.append(trace)
            next_trace_idx += 1

            if job.correction_token is not None:
                accepted_prefix = job.drafted_tokens[: job.accepted_tokens]
                pieces: List[torch.Tensor] = [job.base_ids.to(device)]
                if accepted_prefix:
                    acc_tensor = torch.tensor(
                        [accepted_prefix], dtype=torch.long, device=device
                    )
                    pieces.append(acc_tensor)

                if state.steps < max_new_tokens:
                    pieces.append(job.correction_token.to(device))
                    state.steps += 1

                state.generated_ids = torch.cat(pieces, dim=-1)
                if (
                    state.generated_ids[0, -1].item() == tokenizer.eos_token_id
                    or state.steps >= max_new_tokens
                ):
                    state.finished = True
                    break

                if verbose:
                    print(
                        f"Verify {trace.round_idx:3d}  server={trace.server_id}  "
                        f"drafted={trace.drafted_tokens}  accepted={trace.accepted_tokens}  "
                        f"failed=True  t={job.finish_time - job.submit_time:.3f}s"
                    )

                reset_epoch(current_time)
            else:
                maybe_finish_from_full_accept()
                if verbose:
                    print(
                        f"Verify {trace.round_idx:3d}  server={trace.server_id}  "
                        f"drafted={trace.drafted_tokens}  accepted={trace.accepted_tokens}  "
                        f"failed=False  t={job.finish_time - job.submit_time:.3f}s"
                    )

    if not state.finished and best_verified_len > 0:
        accepted_tokens = epoch_drafted_tokens[:best_verified_len]
        if accepted_tokens:
            acc_tensor = torch.tensor([accepted_tokens], dtype=torch.long, device=device)
            state.generated_ids = torch.cat([epoch_base_ids.to(device), acc_tensor], dim=-1)

    state.cumulative_sim_time = current_time
    wall_time = time.time() - wall_start
    acceptance_rate = (
        state.total_accepted / state.total_drafted if state.total_drafted > 0 else 0.0
    )
    avg_lookahead = (
        sum(state.lookahead_history) / len(state.lookahead_history)
        if state.lookahead_history
        else 0.0
    )

    per_device_result = {
        "device_id": state.device_id,
        "prompt_text": state.prompt_text,
        "final_text": tokenizer.decode(state.generated_ids[0], skip_special_tokens=True),
        "total_time": wall_time,
        "acceptance_rate": acceptance_rate,
        "total_drafted": state.total_drafted,
        "total_accepted": state.total_accepted,
        "avg_lookahead": avg_lookahead,
        "loop_counts": state.loop_counts,
        "total_sim_time": state.cumulative_sim_time,
        "total_target_calls": state.total_target_calls,
        "canceled_jobs": state.canceled_jobs,
    }

    aggregate = {
        "baseline": "DSI",
        "draft_device_id": state.device_id,
        "num_target_servers": num_target_servers,
        "total_rounds": len(traces),
        "wall_time": wall_time,
        "avg_acceptance_rate": acceptance_rate,
        "total_drafted_all": state.total_drafted,
        "total_accepted_all": state.total_accepted,
        "total_target_calls": state.total_target_calls,
        "lookahead": lookahead,
        "avg_lookahead": avg_lookahead,
        "total_sim_time": state.cumulative_sim_time,
        "avg_goodput": state.total_accepted / max(1e-12, state.cumulative_sim_time),
        "draft_time": state.cumulative_draft_time,
        "send_time": state.cumulative_send_time,
        "verify_time": state.cumulative_verify_time,
        "recv_time": state.cumulative_recv_time,
        "canceled_jobs": state.canceled_jobs,
        "edge_flops": edge_flops,
    }

    if verbose:
        print("\n" + "=" * 80)
        print("DSI aggregate metrics")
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
            f"draft={aggregate['draft_time']:.3f}s  "
            f"send={aggregate['send_time']:.3f}s  "
            f"verify={aggregate['verify_time']:.3f}s  "
            f"recv={aggregate['recv_time']:.3f}s  "
            f"canceled_jobs={aggregate['canceled_jobs']}"
        )

    return traces, per_device_result, aggregate


def run_dataset_eval(
    sample_json: str,
    dataset: Optional[str] = None,
    lookahead: int = 4,
    num_target_servers: int = 7,
    edge_flops: float = 100.0,
    max_new_tokens: int = 128,
    condition_seed: int = 42,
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
    print("[DSI] GSM8K single-device / multi-target-server evaluation")
    print(f"  sample file: {sample_json}")
    print(f"  dataset: {dataset_name}")
    print(f"  draft device: d{strongest_cfg.device_id}")
    print(
        f"  total samples={len(prompts)}  lookahead={lookahead}  "
        f"target_servers={num_target_servers}  max_new_tokens={max_new_tokens}"
    )
    print("=" * 80)

    all_traces: List[DSITrace] = []
    per_sample_acceptance: List[float] = []
    per_sample_sim_time: List[float] = []
    per_sample_accepted: List[int] = []
    per_sample_drafted: List[int] = []
    per_sample_target_calls: List[int] = []
    per_sample_canceled_jobs: List[int] = []
    per_sample_draft_time: List[float] = []
    per_sample_send_time: List[float] = []
    per_sample_verify_time: List[float] = []
    per_sample_recv_time: List[float] = []
    total_wall_start = time.time()

    for sample_idx, prompt in enumerate(prompts):
        print("\n" + "-" * 70)
        print(f"[sample {sample_idx + 1:>2}/{len(prompts)}] source idx: {source_indices[sample_idx]}")
        suffix = "..." if len(prompt) > 80 else ""
        print(f"  prompt: {prompt[:80]}{suffix}")

        traces, result, aggregate = edge_cloud_dsi_decode(
            prompt_text=prompt,
            target_model=target_model,
            draft_model=draft_model,
            tokenizer=tokenizer,
            draft_device_config=strongest_cfg,
            num_target_servers=num_target_servers,
            lookahead=lookahead,
            edge_flops=edge_flops,
            draft_model_params=infer_model_param_count(draft_model),
            target_model_params=infer_model_param_count(target_model),
            max_new_tokens=max_new_tokens,
            condition_seed=condition_seed,
            verbose=verbose_per_sample,
        )

        all_traces.extend(traces)
        per_sample_acceptance.append(result["acceptance_rate"])
        per_sample_sim_time.append(aggregate["total_sim_time"])
        per_sample_accepted.append(aggregate["total_accepted_all"])
        per_sample_drafted.append(aggregate["total_drafted_all"])
        per_sample_target_calls.append(aggregate["total_target_calls"])
        per_sample_canceled_jobs.append(aggregate["canceled_jobs"])
        per_sample_draft_time.append(aggregate["draft_time"])
        per_sample_send_time.append(aggregate["send_time"])
        per_sample_verify_time.append(aggregate["verify_time"])
        per_sample_recv_time.append(aggregate["recv_time"])
        print(
            f"  -> rounds={aggregate['total_rounds']}  "
            f"avg_goodput={aggregate['avg_goodput']:.2f}tok/s  "
            f"acceptance={result['acceptance_rate'] * 100:.1f}%  "
            f"canceled_jobs={aggregate['canceled_jobs']}"
        )

    total_wall = time.time() - total_wall_start
    total_accepted = sum(per_sample_accepted)
    total_sim_time = sum(per_sample_sim_time)
    total_drafted = sum(per_sample_drafted)
    total_target_calls = sum(per_sample_target_calls)
    total_canceled_jobs = sum(per_sample_canceled_jobs)
    total_draft = sum(per_sample_draft_time)
    total_send = sum(per_sample_send_time)
    total_verify = sum(per_sample_verify_time)
    total_recv = sum(per_sample_recv_time)

    overall_acc = sum(per_sample_acceptance) / max(1, len(per_sample_acceptance))
    overall_gp = total_accepted / max(1e-12, total_sim_time)

    print("\n" + "=" * 80)
    print("[DSI] full summary")
    print("=" * 80)
    print(
        f"wall={total_wall:.1f}s  total_samples={len(prompts)}  "
        f"total_sim_rounds={len(all_traces)}"
    )
    print(f"overall_avg_acceptance: {overall_acc * 100:.2f}%")
    print(f"overall_sim_time:       {total_sim_time:.3f} s")
    print(f"overall_goodput:        {overall_gp:.2f} tok/s")
    print(f"overall_draft_time:     {total_draft:.3f} s")
    print(f"overall_send_time:      {total_send:.3f} s")
    print(f"overall_verify_time:    {total_verify:.3f} s")
    print(f"overall_recv_time:      {total_recv:.3f} s")
    print(f"submitted_target_jobs:  {total_target_calls}")
    print(f"canceled_jobs:          {total_canceled_jobs}")

    aggregate_record = {
        "total_rounds": total_target_calls,
        "wall_time": total_wall,
        "avg_acceptance_rate": overall_acc,
        "total_drafted_all": total_drafted,
        "total_accepted_all": total_accepted,
        "total_target_calls": total_target_calls,
        "completed_target_calls": len(all_traces),
        "canceled_jobs": total_canceled_jobs,
        "target_token_budget": lookahead,
        "draft_model_params": infer_model_param_count(draft_model),
        "target_model_params": infer_model_param_count(target_model),
        "budget_utilization": total_drafted / max(1, total_target_calls * lookahead),
        "total_sim_time": total_sim_time,
        "avg_sim_time_per_round": total_sim_time / max(1, total_target_calls),
        "avg_goodput": overall_gp,
        "avg_draft_time_per_round": total_draft / max(1, total_target_calls),
        "avg_transmission_time_per_round": (total_send + total_recv)
        / max(1, total_target_calls),
        "avg_verification_time_per_round": total_verify / max(1, total_target_calls),
    }
    record = build_experiment_record(
        method="dsi",
        dataset=str(dataset_name),
        sample_path=sample_json,
        draft_model_path=draft_model_path,
        target_model_path=target_model_path,
        num_draft_devices=1,
        target_token_budget=lookahead,
        condition_seed=condition_seed,
        aggregate=aggregate_record,
        extra={
            "lookahead": lookahead,
            "num_target_servers": num_target_servers,
            "edge_flops": edge_flops,
            "completed_target_calls": len(all_traces),
            "canceled_jobs": total_canceled_jobs,
            "timing_scope": "per_submitted_target_job_async",
        },
    )
    append_jsonl(output_jsonl, record)


def run_lookahead_sweep(
    sample_json: str,
    lookaheads: Sequence[int],
    num_target_servers: int = 7,
    edge_flops: float = 100.0,
    max_new_tokens: int = 128,
    condition_seed: int = 42,
) -> None:
    print("=" * 80)
    print("[DSI] lookahead sweep")
    print("=" * 80)
    for lookahead in lookaheads:
        print(f"\n[lookahead={lookahead}]")
        run_dataset_eval(
            sample_json=sample_json,
            lookahead=lookahead,
            num_target_servers=num_target_servers,
            edge_flops=edge_flops,
            max_new_tokens=max_new_tokens,
            condition_seed=condition_seed,
            verbose_per_sample=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DSI baseline rewritten under the local simulation framework"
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
    parser.add_argument("--lookahead", type=int, default=4, help="fixed draft lookahead k")
    parser.add_argument(
        "--lookahead_sweep",
        type=str,
        default="",
        help="comma-separated lookahead list",
    )
    parser.add_argument(
        "--num_target_servers",
        type=int,
        default=7,
        help="number of parallel target servers",
    )
    parser.add_argument("--edge_flops", type=float, default=100.0, help="edge target FLOPS")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="maximum generated tokens")
    parser.add_argument("--seed", type=int, default=42, help="condition simulation seed")
    parser.add_argument("--verbose", action="store_true", help="print per-round details")
    args = parser.parse_args()

    if args.lookahead_sweep:
        lookaheads = [int(x) for x in args.lookahead_sweep.split(",") if x.strip()]
        run_lookahead_sweep(
            sample_json=args.sample_json,
            lookaheads=lookaheads,
            num_target_servers=args.num_target_servers,
            edge_flops=args.edge_flops,
            max_new_tokens=args.max_new_tokens,
            condition_seed=args.seed,
        )
    else:
        run_dataset_eval(
            sample_json=args.sample_json,
            dataset=args.dataset,
            lookahead=args.lookahead,
            num_target_servers=args.num_target_servers,
            edge_flops=args.edge_flops,
            max_new_tokens=args.max_new_tokens,
            condition_seed=args.seed,
            verbose_per_sample=args.verbose,
            output_jsonl=args.output_jsonl,
        )
