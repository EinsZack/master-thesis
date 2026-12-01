"""
Edge-cloud baseline 1: static uniform allocation + fixed chain speculative decoding.

This file keeps the simulation frame used by edge_cloud_sim.py:
- dynamic per-round device conditions,
- a fixed target-side validation budget N_max,
- per-device draft/network/verify/return latency accounting,
- per-round goodput = accepted tokens / simulated round time.

Only the policy is changed:
- system layer: statically split N_max across active draft devices;
- generation layer: each device drafts one greedy chain with fixed length K_i = N_i.
No draft tree, no confidence pruning, no semantic/history controller.
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from common_sim import (
    COMPUTE_TIME_SCALE,
    DEFAULT_DEVICE_CONFIG_SPECS,
    TOKEN_TRANSFER_BYTES,
    append_jsonl,
    build_experiment_record,
    infer_model_param_count,
    load_grouped_samples,
    parse_model_path_args,
    select_torch_device,
    summarize_sync_round_component_times,
)


device = select_torch_device()
print(f"Using device: {device}")

draft_model_path, target_model_path = parse_model_path_args(
    default_draft_model_path="./model/Qwen2.5-0.5B-Instruct",
    default_target_model_path="./model/Qwen2.5-1.5B-Instruct",
)

if not os.path.exists(draft_model_path) or not os.path.exists(target_model_path):
    raise FileNotFoundError(
        "Local model directories are missing. Please check ./model paths."
    )

print("Loading tokenizer from local target model...")
tokenizer = AutoTokenizer.from_pretrained(target_model_path, local_files_only=True)

print("Loading local draft model...")
draft_model = AutoModelForCausalLM.from_pretrained(
    draft_model_path,
    torch_dtype=torch.float16,
    local_files_only=True,
).to(device)

print("Loading local target model...")
target_model = AutoModelForCausalLM.from_pretrained(
    target_model_path,
    torch_dtype=torch.float16,
    local_files_only=True,
).to(device)

DRAFT_MODEL_PARAMS = infer_model_param_count(draft_model)
TARGET_MODEL_PARAMS = infer_model_param_count(target_model)

print("Models loaded.")
print(f"Draft model params: {DRAFT_MODEL_PARAMS / 1e9:.3f}B")
print(f"Target model params: {TARGET_MODEL_PARAMS / 1e9:.3f}B\n")

PAD_TOKEN_ID = tokenizer.pad_token_id
if PAD_TOKEN_ID is None:
    PAD_TOKEN_ID = tokenizer.eos_token_id


@dataclass
class DeviceSimConfig:
    device_id: int
    flops_tflops: float
    bandwidth_gbps: float
    latency_ms: float
    flops_noise_std: float = 0.05
    bw_noise_std: float = 0.10
    burst_prob: float = 0.05
    drop_prob: float = 0.05
    burst_bw_multiplier: float = 2.0
    drop_bw_multiplier: float = 0.2


@dataclass
class PerDeviceConditions:
    device_id: int
    effective_flops: float
    effective_bandwidth: float
    latency_ms: float
    event_type: str


@dataclass
class ChainDeviceState:
    device_id: int
    prompt_text: str
    generated_ids: torch.Tensor
    steps: int = 0
    finished: bool = False

    drafted_tokens: List[int] = field(default_factory=list)
    loop_counts: int = 0
    total_drafted: int = 0
    total_accepted: int = 0
    chain_lengths: List[int] = field(default_factory=list)
    ema_reward_per_node: float = 0.0

    round_allocated_tokens: int = 0
    round_actual_tokens: int = 0
    round_accepted_tokens: int = 0
    round_t_draft: float = 0.0
    round_t_net_send: float = 0.0
    round_t_net_recv: float = 0.0

    cumulative_sim_time: float = 0.0
    cumulative_draft_time: float = 0.0
    cumulative_net_send_time: float = 0.0
    cumulative_net_recv_time: float = 0.0


@dataclass
class ChainRoundState:
    round_idx: int
    target_budget: int
    allocated_tokens: Dict[int, int]
    budget_used: int
    budget_utilization: float
    chain_length_per_device: Dict[int, int]
    accepted_tokens: Dict[int, int]
    reward_per_token: Dict[int, float]
    conditions: Dict[int, PerDeviceConditions]
    t_draft: Dict[int, float]
    t_net_send: Dict[int, float]
    t_net_recv: Dict[int, float]
    t_verify: float
    t_round_total: float
    total_accepted: int
    goodput: float
    fallback_device_ids: List[int]


class DynamicConditionSimulator:
    def __init__(
        self,
        device_configs: List[DeviceSimConfig],
        seed: Optional[int] = None,
    ):
        self.configs = {cfg.device_id: cfg for cfg in device_configs}
        self._rng = random.Random(seed)

    def sample_round_conditions(
        self, round_idx: int
    ) -> Dict[int, PerDeviceConditions]:
        return {
            did: self._sample_device(cfg, round_idx)
            for did, cfg in self.configs.items()
        }

    def _sample_device(
        self, cfg: DeviceSimConfig, round_idx: int
    ) -> PerDeviceConditions:
        flops_noise = 1.0 + self._rng.gauss(0.0, cfg.flops_noise_std)
        bw_noise = 1.0 + self._rng.gauss(0.0, cfg.bw_noise_std)

        periodic_flops = 1.0 + 0.10 * math.sin(2 * math.pi * round_idx / 20.0)
        periodic_bw = 1.0 + 0.10 * math.cos(2 * math.pi * round_idx / 26.0)

        event_type = "normal"
        event_bw_mult = 1.0
        r = self._rng.random()
        if r < cfg.burst_prob:
            event_type = "burst"
            event_bw_mult = cfg.burst_bw_multiplier
        elif r < cfg.burst_prob + cfg.drop_prob:
            event_type = "drop"
            event_bw_mult = cfg.drop_bw_multiplier

        return PerDeviceConditions(
            device_id=cfg.device_id,
            effective_flops=max(
                0.01, cfg.flops_tflops * flops_noise * periodic_flops
            ),
            effective_bandwidth=max(
                1e-4,
                cfg.bandwidth_gbps * bw_noise * periodic_bw * event_bw_mult,
            ),
            latency_ms=cfg.latency_ms,
            event_type=event_type,
        )


def static_uniform_allocate(target_budget: int, device_ids: List[int]) -> Dict[int, int]:
    if not device_ids:
        return {}
    base = target_budget // len(device_ids)
    remainder = target_budget - base * len(device_ids)
    result = {did: base for did in device_ids}
    for did in sorted(device_ids)[:remainder]:
        result[did] += 1
    return result


def estimate_cost_per_token(
    condition: PerDeviceConditions,
    seq_len: float,
    draft_model_params: float,
) -> float:
    compute_t = COMPUTE_TIME_SCALE * (2.0 * draft_model_params * seq_len) / max(
        1e-12, condition.effective_flops * 1e12
    )
    network_t = TOKEN_TRANSFER_BYTES / max(1.0, condition.effective_bandwidth * 1e9)
    fixed_latency_t = condition.latency_ms / 1000.0
    return compute_t + network_t + fixed_latency_t


def reward_allocate(
    target_budget: int,
    conditions: Dict[int, PerDeviceConditions],
    device_states: List[ChainDeviceState],
    avg_seq_len: float,
    draft_model_params: float,
    min_explore_tokens: int = 4,
) -> Dict[int, int]:
    if not conditions:
        return {}
    state_map = {state.device_id: state for state in device_states}
    device_ids = list(conditions.keys())
    weights = {}
    for did in device_ids:
        cost = estimate_cost_per_token(
            conditions[did], avg_seq_len, draft_model_params
        )
        weights[did] = state_map[did].ema_reward_per_node / max(1e-12, cost)

    total_weight = sum(weights.values())
    if total_weight <= 0:
        return static_uniform_allocate(target_budget, device_ids)

    raw = {}
    for did in device_ids:
        proportional = int(target_budget * weights[did] / total_weight)
        raw[did] = max(min_explore_tokens, proportional)

    result = dict(raw)
    diff = target_budget - sum(result.values())
    while diff != 0 and device_ids:
        sorted_ids = sorted(device_ids, key=lambda d: result[d], reverse=True)
        changed = False
        for did in sorted_ids:
            if diff == 0:
                break
            if diff > 0:
                result[did] += 1
                diff -= 1
                changed = True
            elif result[did] > 0:
                result[did] -= 1
                diff += 1
                changed = True
        if not changed:
            break
    return result


def cost_aware_allocate(
    target_budget: int,
    conditions: Dict[int, PerDeviceConditions],
    avg_seq_len: float,
    draft_model_params: float,
) -> Dict[int, int]:
    if not conditions:
        return {}
    device_ids = list(conditions.keys())
    weights = {}
    for did in device_ids:
        cost = estimate_cost_per_token(
            conditions[did], avg_seq_len, draft_model_params
        )
        weights[did] = 1.0 / max(1e-12, cost)
    total_weight = sum(weights.values())
    if total_weight <= 0:
        return static_uniform_allocate(target_budget, device_ids)

    raw = {
        did: int(target_budget * weights[did] / total_weight)
        for did in device_ids
    }
    result = dict(raw)
    diff = target_budget - sum(result.values())
    while diff != 0 and device_ids:
        sorted_ids = sorted(device_ids, key=lambda d: weights[d], reverse=True)
        changed = False
        for did in sorted_ids:
            if diff == 0:
                break
            if diff > 0:
                result[did] += 1
                diff -= 1
                changed = True
            elif result[did] > 0:
                result[did] -= 1
                diff += 1
                changed = True
        if not changed:
            break
    return result


def compute_t_draft(
    actual_tokens: int,
    draft_params: float,
    seq_len: float,
    effective_flops: float,
) -> float:
    return COMPUTE_TIME_SCALE * actual_tokens * (2.0 * draft_params * seq_len) / (
        effective_flops * 1e12
    )


def compute_t_net_send(
    num_paths: int,
    avg_path_len: float,
    effective_bandwidth: float,
    latency_ms: float,
) -> float:
    bytes_sent = num_paths * avg_path_len * TOKEN_TRANSFER_BYTES
    return bytes_sent / max(1.0, effective_bandwidth * 1e9) + latency_ms / 1000.0


def compute_t_verify(
    target_params: float,
    generated_tokens: int,
    max_seq_len: int,
    cloud_flops: float,
) -> float:
    return COMPUTE_TIME_SCALE * (2.0 * target_params * generated_tokens * max_seq_len) / (
        cloud_flops * 1e12
    )


def compute_t_net_recv(tokens_returned: int, effective_bandwidth: float) -> float:
    return (tokens_returned * TOKEN_TRANSFER_BYTES) / max(1.0, effective_bandwidth * 1e9)


def compute_round_total_time(
    per_device_t_draft: Dict[int, float],
    per_device_t_net_send: Dict[int, float],
    t_verify: float,
    per_device_t_net_recv: Dict[int, float],
) -> float:
    if per_device_t_draft:
        sync_point = max(
            per_device_t_draft[did] + per_device_t_net_send[did]
            for did in per_device_t_draft
        )
    else:
        sync_point = 0.0
    recv_point = max(per_device_t_net_recv.values()) if per_device_t_net_recv else 0.0
    return sync_point + t_verify + recv_point


def build_static_draft_chain(
    draft_model,
    generated_ids: torch.Tensor,
    chain_length: int,
    eos_token_id: int,
) -> List[int]:
    drafted_tokens: List[int] = []
    current_ids = generated_ids.clone()

    for _ in range(max(0, chain_length)):
        with torch.no_grad():
            outputs = draft_model(current_ids)
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1)

        token_id = next_token.item()
        drafted_tokens.append(token_id)
        current_ids = torch.cat([current_ids, next_token.reshape(1, 1)], dim=-1)
        if token_id == eos_token_id:
            break

    return drafted_tokens


def handle_fallback_devices(
    target_model,
    fallback_devices: List[ChainDeviceState],
    eos_token_id: int,
) -> None:
    for dev in fallback_devices:
        with torch.no_grad():
            output = target_model(dev.generated_ids)
            next_token = torch.argmax(output.logits[:, -1, :], dim=-1).reshape(1, 1)
        dev.generated_ids = torch.cat([dev.generated_ids, next_token], dim=-1)
        dev.steps += 1
        if next_token.item() == eos_token_id:
            dev.finished = True


def multi_device_batch_verify_chains(
    target_model,
    active_devices: List[ChainDeviceState],
) -> Dict[int, Tuple[int, List[int], torch.Tensor]]:
    max_seq_len = max(
        dev.generated_ids.shape[1] + len(dev.drafted_tokens)
        for dev in active_devices
    )

    batched_input_ids = []
    attention_masks = []
    prompt_lens = []
    chain_tokens = []
    device_ids = []

    for dev in active_devices:
        seq = torch.cat(
            [
                dev.generated_ids[0],
                torch.tensor(dev.drafted_tokens, dtype=torch.long, device=device),
            ]
        )
        real_len = len(seq)
        pad_len = max_seq_len - real_len
        if pad_len > 0:
            seq = torch.cat(
                [
                    seq,
                    torch.full(
                        (pad_len,), PAD_TOKEN_ID, dtype=torch.long, device=device
                    ),
                ]
            )

        mask = torch.cat(
            [
                torch.ones(real_len, dtype=torch.long, device=device),
                torch.zeros(pad_len, dtype=torch.long, device=device),
            ]
        )

        batched_input_ids.append(seq)
        attention_masks.append(mask)
        prompt_lens.append(dev.generated_ids.shape[1])
        chain_tokens.append(dev.drafted_tokens)
        device_ids.append(dev.device_id)

    with torch.no_grad():
        target_outputs = target_model(
            input_ids=torch.stack(batched_input_ids),
            attention_mask=torch.stack(attention_masks),
        )
    target_logits = target_outputs.logits

    results: Dict[int, Tuple[int, List[int], torch.Tensor]] = {}
    for row_idx, did in enumerate(device_ids):
        prompt_len = prompt_lens[row_idx]
        tokens = chain_tokens[row_idx]
        preds = torch.argmax(
            target_logits[row_idx, prompt_len - 1: prompt_len - 1 + len(tokens), :],
            dim=-1,
        )

        accepted = 0
        for j, token_id in enumerate(tokens):
            if token_id == preds[j].item():
                accepted += 1
            else:
                break

        bonus_token = torch.argmax(
            target_logits[row_idx, prompt_len - 1 + accepted, :]
        ).reshape(1, 1)
        results[did] = (accepted, tokens, bonus_token)

    return results


def edge_cloud_static_chain_decode(
    prompt_texts: List[str],
    target_model,
    draft_model,
    tokenizer,
    device_configs: List[DeviceSimConfig],
    target_token_budget: int = 200,
    cloud_flops: float = 100.0,
    draft_model_params: Optional[float] = None,
    target_model_params: Optional[float] = None,
    max_new_tokens: int = 128,
    condition_seed: Optional[int] = None,
    allocation_mode: str = "equal",
    verbose: bool = True,
) -> Tuple[List[ChainRoundState], List[Dict], Dict]:
    eos_token_id = tokenizer.eos_token_id
    num_devices = len(prompt_texts)
    assert num_devices == len(device_configs), (
        "prompt_texts length must match device_configs length"
    )

    if draft_model_params is None:
        draft_model_params = infer_model_param_count(draft_model)
    if target_model_params is None:
        target_model_params = infer_model_param_count(target_model)

    devices: List[ChainDeviceState] = []
    for cfg in device_configs:
        input_ids = tokenizer.encode(
            prompt_texts[cfg.device_id], return_tensors="pt"
        ).to(device)
        devices.append(
            ChainDeviceState(
                device_id=cfg.device_id,
                prompt_text=prompt_texts[cfg.device_id],
                generated_ids=input_ids.clone(),
            )
        )

    simulator = DynamicConditionSimulator(device_configs, seed=condition_seed)
    if allocation_mode not in {"equal", "reward", "cost"}:
        raise ValueError("allocation_mode must be one of: equal, reward, cost")

    if verbose:
        print(
            f"\n--- {allocation_mode} allocation + fixed chain baseline "
            f"({num_devices} devices) ---"
        )
        print(f"System layer: {allocation_mode} N_max={target_token_budget}")
        print(
            f"Simulation params: draft={draft_model_params / 1e9:.3f}B  "
            f"target={target_model_params / 1e9:.3f}B"
        )
        print("Generation layer: fixed greedy chain, K_i = N_i\n")

    sim_rounds: List[ChainRoundState] = []
    total_sim_time = 0.0
    total_target_calls = 0
    total_allocated_tokens_all = 0
    total_actual_tokens_all = 0
    total_accepted_all = 0
    wall_start = time.time()
    round_idx = 0

    with torch.no_grad():
        while not all(dev.finished for dev in devices):
            for dev in devices:
                if not dev.finished and dev.steps >= max_new_tokens:
                    dev.finished = True
            if all(dev.finished for dev in devices):
                break

            active_devs = [d for d in devices if not d.finished]
            round_conditions = simulator.sample_round_conditions(round_idx)
            active_conditions = {
                d.device_id: round_conditions[d.device_id] for d in active_devs
            }

            active_ids = [d.device_id for d in active_devs]
            if allocation_mode in {"reward", "cost"}:
                avg_seq_len = sum(d.generated_ids.shape[1] for d in active_devs) / max(
                    1, len(active_devs)
                )
                if allocation_mode == "reward":
                    budget_map = reward_allocate(
                        target_token_budget,
                        active_conditions,
                        active_devs,
                        avg_seq_len,
                        draft_model_params,
                    )
                else:
                    budget_map = cost_aware_allocate(
                        target_token_budget,
                        active_conditions,
                        avg_seq_len,
                        draft_model_params,
                    )
            else:
                budget_map = static_uniform_allocate(target_token_budget, active_ids)

            chain_devices: List[ChainDeviceState] = []
            fallback_devices: List[ChainDeviceState] = []

            for dev in active_devs:
                dev.loop_counts += 1
                allocated = budget_map[dev.device_id]
                dev.round_allocated_tokens = allocated
                dev.round_accepted_tokens = 0
                dev.round_t_draft = 0.0
                dev.round_t_net_send = 0.0
                dev.round_t_net_recv = 0.0

                if allocated <= 0:
                    dev.drafted_tokens = []
                    dev.round_actual_tokens = 0
                    fallback_devices.append(dev)
                    continue

                drafted_tokens = build_static_draft_chain(
                    draft_model,
                    dev.generated_ids,
                    chain_length=allocated,
                    eos_token_id=eos_token_id,
                )
                dev.drafted_tokens = drafted_tokens
                dev.round_actual_tokens = len(drafted_tokens)
                dev.chain_lengths.append(len(drafted_tokens))
                dev.total_drafted += len(drafted_tokens)

                if drafted_tokens:
                    chain_devices.append(dev)
                else:
                    fallback_devices.append(dev)

            if fallback_devices:
                handle_fallback_devices(target_model, fallback_devices, eos_token_id)

            per_device_t_draft: Dict[int, float] = {}
            per_device_t_net_send: Dict[int, float] = {}

            for dev in chain_devices:
                cond = active_conditions[dev.device_id]
                seq_len = dev.generated_ids.shape[1]
                chain_len = dev.round_actual_tokens
                t_d = compute_t_draft(
                    chain_len, draft_model_params, seq_len, cond.effective_flops
                )
                t_s = compute_t_net_send(
                    num_paths=1,
                    avg_path_len=chain_len,
                    effective_bandwidth=cond.effective_bandwidth,
                    latency_ms=cond.latency_ms,
                )
                dev.round_t_draft = t_d
                dev.round_t_net_send = t_s
                per_device_t_draft[dev.device_id] = t_d
                per_device_t_net_send[dev.device_id] = t_s

            verify_results: Dict[int, Tuple[int, List[int], torch.Tensor]] = {}
            t_verify = 0.0
            if chain_devices:
                total_verify_tokens = sum(d.round_actual_tokens for d in chain_devices)
                cloud_max_seq_len = max(
                    d.generated_ids.shape[1] + d.round_actual_tokens
                    for d in chain_devices
                )
                t_verify = compute_t_verify(
                    target_model_params,
                    total_verify_tokens,
                    cloud_max_seq_len,
                    cloud_flops,
                )
                total_target_calls += 1
                verify_results = multi_device_batch_verify_chains(
                    target_model, chain_devices
                )

            per_device_t_net_recv: Dict[int, float] = {}
            round_accepted: Dict[int, int] = {}
            round_reward: Dict[int, float] = {}

            for dev in chain_devices:
                accepted, drafted_tokens, bonus_token = verify_results[dev.device_id]
                dev.total_accepted += accepted
                dev.round_accepted_tokens = accepted

                if accepted > 0:
                    accepted_tensor = torch.tensor(
                        [drafted_tokens[:accepted]],
                        dtype=torch.long,
                        device=device,
                    )
                    dev.generated_ids = torch.cat(
                        [dev.generated_ids, accepted_tensor], dim=-1
                    )
                dev.generated_ids = torch.cat([dev.generated_ids, bonus_token], dim=-1)
                dev.steps += accepted + 1
                if bonus_token.item() == eos_token_id:
                    dev.finished = True

                cond = active_conditions[dev.device_id]
                t_r = compute_t_net_recv(accepted + 1, cond.effective_bandwidth)
                dev.round_t_net_recv = t_r
                per_device_t_net_recv[dev.device_id] = t_r

                round_accepted[dev.device_id] = accepted
                round_reward[dev.device_id] = accepted / max(
                    1, dev.round_allocated_tokens
                )
                dev.ema_reward_per_node = (
                    0.8 * dev.ema_reward_per_node + 0.2 * round_reward[dev.device_id]
                )

                dev.cumulative_draft_time += dev.round_t_draft
                dev.cumulative_net_send_time += dev.round_t_net_send
                dev.cumulative_net_recv_time += t_r

            t_round = compute_round_total_time(
                per_device_t_draft,
                per_device_t_net_send,
                t_verify,
                per_device_t_net_recv,
            )
            total_sim_time += t_round
            for dev in chain_devices:
                dev.cumulative_sim_time += t_round

            round_total_accepted = sum(round_accepted.values())
            total_accepted_all += round_total_accepted
            total_allocated_tokens_all += sum(budget_map.values())
            actual_tokens_this_round = sum(d.round_actual_tokens for d in chain_devices)
            total_actual_tokens_all += actual_tokens_this_round
            goodput = round_total_accepted / t_round if t_round > 0 else 0.0
            sum_allocated = sum(budget_map.values())

            round_state = ChainRoundState(
                round_idx=round_idx,
                target_budget=target_token_budget,
                allocated_tokens=dict(budget_map),
                budget_used=actual_tokens_this_round,
                budget_utilization=actual_tokens_this_round
                / max(1, sum_allocated),
                chain_length_per_device={
                    d.device_id: d.round_actual_tokens for d in chain_devices
                },
                accepted_tokens=dict(round_accepted),
                reward_per_token=dict(round_reward),
                conditions=dict(active_conditions),
                t_draft=dict(per_device_t_draft),
                t_net_send=dict(per_device_t_net_send),
                t_net_recv=dict(per_device_t_net_recv),
                t_verify=t_verify,
                t_round_total=t_round,
                total_accepted=round_total_accepted,
                goodput=goodput,
                fallback_device_ids=[d.device_id for d in fallback_devices],
            )
            sim_rounds.append(round_state)

            if verbose:
                alloc_str = " ".join(
                    f"d{did}:{budget_map[did]}" for did in sorted(budget_map)
                )
                acc_str = " ".join(
                    f"d{did}:{round_accepted.get(did, 0)}"
                    for did in sorted(budget_map)
                )
                chain_str = " ".join(
                    f"d{did}:{round_state.chain_length_per_device.get(did, 0)}"
                    for did in sorted(budget_map)
                )
                print(
                    f"Round {round_idx:3d}  "
                    f"N=[{alloc_str}] sum={sum_allocated}/{target_token_budget}  "
                    f"K=[{chain_str}]  acc=[{acc_str}]  "
                    f"goodput={goodput:.2f}tok/s  "
                    f"t={t_round * 1000:.2f}ms  "
                    f"fb={[d.device_id for d in fallback_devices]}"
                )

            round_idx += 1

    wall_time = time.time() - wall_start

    per_device_results = []
    for dev in devices:
        final_text = tokenizer.decode(dev.generated_ids[0], skip_special_tokens=True)
        acceptance_rate = (
            dev.total_accepted / dev.total_drafted if dev.total_drafted > 0 else 0.0
        )
        avg_chain_len = (
            sum(dev.chain_lengths) / len(dev.chain_lengths)
            if dev.chain_lengths
            else 0.0
        )

        per_device_results.append(
            {
                "device_id": dev.device_id,
                "prompt_text": dev.prompt_text,
                "final_text": final_text,
                "total_time": wall_time,
                "acceptance_rate": acceptance_rate,
                "total_drafted": dev.total_drafted,
                "total_accepted": dev.total_accepted,
                "avg_chain_length": avg_chain_len,
                "loop_counts": dev.loop_counts,
                "total_sim_time": dev.cumulative_sim_time,
            }
        )

    all_acceptance = [r["acceptance_rate"] for r in per_device_results]
    aggregate = {
        "baseline": f"{allocation_mode}_static_chain",
        "num_devices": num_devices,
        "total_rounds": round_idx,
        "wall_time": wall_time,
        "avg_acceptance_rate": sum(all_acceptance) / len(all_acceptance),
        "total_drafted_all": sum(r["total_drafted"] for r in per_device_results),
        "total_accepted_all": sum(r["total_accepted"] for r in per_device_results),
        "total_target_calls": total_target_calls,
        "target_token_budget": target_token_budget,
        "draft_model_params": draft_model_params,
        "target_model_params": target_model_params,
        "total_allocated_tokens_all": total_allocated_tokens_all,
        "avg_allocated_tokens_per_round": total_allocated_tokens_all
        / max(1, round_idx),
        "budget_utilization": total_actual_tokens_all
        / max(1, total_allocated_tokens_all),
        "avg_reward_per_token": total_accepted_all
        / max(1, total_allocated_tokens_all),
        "total_sim_time": total_sim_time,
        "avg_sim_time_per_round": total_sim_time / max(1, round_idx),
        "avg_goodput": total_accepted_all / max(1e-12, total_sim_time),
    }

    if verbose:
        print("\n" + "=" * 80)
        print("Per-device results: static uniform + fixed chain")
        print("=" * 80)
        for r in per_device_results:
            print(f"\n--- device {r['device_id']} ---")
            print(f"Prompt: {r['prompt_text'][:40]}...")
            print(f"Generated: {r['final_text'][:100]}...")
            print(
                f"Acceptance: {r['acceptance_rate'] * 100:.2f}%  "
                f"draft/accepted: {r['total_drafted']}/{r['total_accepted']}  "
                f"avg K: {r['avg_chain_length']:.2f}"
            )

        print("\n" + "=" * 80)
        print("Aggregate metrics")
        print("=" * 80)
        print(
            f"devices={aggregate['num_devices']}  "
            f"rounds={aggregate['total_rounds']}  "
            f"wall={aggregate['wall_time']:.2f}s"
        )
        print(
            f"sim_time={aggregate['total_sim_time'] * 1000:.2f}ms  "
            f"avg_round={aggregate['avg_sim_time_per_round'] * 1000:.2f}ms"
        )
        print(
            f"budget_used={aggregate['budget_utilization']:.1%}  "
            f"avg_reward/token={aggregate['avg_reward_per_token']:.4f}"
        )
        print(
            f"avg_acceptance={aggregate['avg_acceptance_rate'] * 100:.2f}%  "
            f"avg_goodput={aggregate['avg_goodput']:.2f} tok/s  "
            f"target_calls={aggregate['total_target_calls']}"
        )

    return sim_rounds, per_device_results, aggregate


DEVICE_CONFIGS = [DeviceSimConfig(**spec) for spec in DEFAULT_DEVICE_CONFIG_SPECS]


def run_dataset_eval(
    sample_json: str,
    dataset: Optional[str] = None,
    target_token_budget: int = 40,
    max_new_tokens: int = 128,
    condition_seed: int = 42,
    allocation_mode: str = "equal",
    verbose_per_sample: bool = False,
    output_jsonl: Optional[str] = None,
    method_id: str = "vanilla_sd",
) -> None:
    num_devices = len(DEVICE_CONFIGS)
    meta, groups = load_grouped_samples(sample_json, num_devices, dataset)
    num_groups = meta["num_groups"]
    group_size = meta["group_size"]
    dataset_name = dataset or meta.get("dataset") or meta.get("source", "unknown")

    assert num_groups == num_devices, (
        f"num_groups ({num_groups}) must match num_devices ({num_devices})"
    )

    print("=" * 80)
    print(f"[Static Chain] GSM8K {allocation_mode} allocation + fixed chain evaluation")
    print(f"  sample file: {sample_json}")
    print(f"  dataset: {dataset_name}")
    print(
        f"  devices={num_devices}  samples/device={group_size}  "
        f"total={num_groups * group_size}"
    )
    print(f"  N_max={target_token_budget}  max_new_tokens={max_new_tokens}")
    print("=" * 80)

    per_device_acc_rates: Dict[int, List[float]] = {
        i: [] for i in range(num_devices)
    }
    per_device_sim_times: Dict[int, List[float]] = {
        i: [] for i in range(num_devices)
    }
    all_sim_rounds: List[ChainRoundState] = []
    total_wall_start = time.time()

    for sample_idx in range(group_size):
        prompt_texts = [
            groups[dev_id][sample_idx]["question"] for dev_id in range(num_devices)
        ]
        src_indices = [
            groups[dev_id][sample_idx]["idx"] for dev_id in range(num_devices)
        ]

        print("\n" + "-" * 70)
        print(f"[sample {sample_idx + 1:>2}/{group_size}] source idx: {src_indices}")
        for dev_id, prompt in enumerate(prompt_texts):
            suffix = "..." if len(prompt) > 60 else ""
            print(f"  d{dev_id}: {prompt[:60]}{suffix}")

        sim_rounds, per_device_results, aggregate = edge_cloud_static_chain_decode(
            prompt_texts,
            target_model,
            draft_model,
            tokenizer,
            device_configs=DEVICE_CONFIGS,
            cloud_flops=100.0,
            target_token_budget=target_token_budget,
            max_new_tokens=max_new_tokens,
            condition_seed=condition_seed,
            allocation_mode=allocation_mode,
            verbose=verbose_per_sample,
        )

        all_sim_rounds.extend(sim_rounds)
        for r in per_device_results:
            did = r["device_id"]
            per_device_acc_rates[did].append(r["acceptance_rate"])
            per_device_sim_times[did].append(r["total_sim_time"])

        acc_str = "  ".join(
            f"d{r['device_id']}:{r['acceptance_rate'] * 100:.1f}%"
            for r in per_device_results
        )
        print(
            f"  -> rounds={aggregate['total_rounds']}  "
            f"avg_goodput={aggregate['avg_goodput']:.2f}tok/s  "
            f"acceptance {acc_str}"
        )

    total_wall = time.time() - total_wall_start

    print("\n" + "=" * 80)
    print("[Baseline 1] full summary")
    print("=" * 80)
    print(
        f"wall={total_wall:.1f}s  total_samples={num_devices * group_size}  "
        f"total_sim_rounds={len(all_sim_rounds)}"
    )

    print(f"\n{'device':>6}  {'avg_acceptance':>14}  {'total_sim_ms':>14}")
    for did in range(num_devices):
        avg_acc = sum(per_device_acc_rates[did]) / len(per_device_acc_rates[did])
        total_sim = sum(per_device_sim_times[did]) * 1000
        print(f"  d{did:<3}  {avg_acc * 100:>12.2f}%  {total_sim:>14.1f}")

    overall_acc = sum(
        v for vals in per_device_acc_rates.values() for v in vals
    ) / (num_devices * group_size)
    total_accepted = sum(rs.total_accepted for rs in all_sim_rounds)
    total_sim_time = sum(rs.t_round_total for rs in all_sim_rounds)
    overall_gp = total_accepted / max(1e-12, total_sim_time)
    overall_util = sum(rs.budget_used for rs in all_sim_rounds) / max(
        1, sum(sum(rs.allocated_tokens.values()) for rs in all_sim_rounds)
    )
    print(f"\noverall_avg_acceptance: {overall_acc * 100:.2f}%")
    print(f"overall_goodput:        {overall_gp:.2f} tok/s")
    print(f"overall_budget_util:    {overall_util:.1%}")

    total_drafted = sum(rs.budget_used for rs in all_sim_rounds)
    aggregate_record = {
        "total_rounds": len(all_sim_rounds),
        "wall_time": total_wall,
        "avg_acceptance_rate": overall_acc,
        "total_drafted_all": total_drafted,
        "total_accepted_all": total_accepted,
        "total_target_calls": len(all_sim_rounds),
        "target_token_budget": target_token_budget,
        "draft_model_params": DRAFT_MODEL_PARAMS,
        "target_model_params": TARGET_MODEL_PARAMS,
        "budget_utilization": overall_util,
        "total_sim_time": total_sim_time,
        "avg_sim_time_per_round": total_sim_time / max(1, len(all_sim_rounds)),
        "avg_goodput": overall_gp,
    }
    aggregate_record.update(summarize_sync_round_component_times(all_sim_rounds))
    record = build_experiment_record(
        method=method_id,
        dataset=str(dataset_name),
        sample_path=sample_json,
        draft_model_path=draft_model_path,
        target_model_path=target_model_path,
        num_draft_devices=num_devices,
        target_token_budget=target_token_budget,
        condition_seed=condition_seed,
        aggregate=aggregate_record,
    )
    append_jsonl(output_jsonl, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Baseline 1: static uniform allocation + fixed chain decoding"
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
    parser.add_argument(
        "--budget",
        type=int,
        default=40,
        help="target validation budget N_max per round",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="maximum generated tokens per sample",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed for dynamic condition simulation",
    )
    parser.add_argument(
        "--allocation_mode",
        type=str,
        default="equal",
        choices=["equal", "reward", "cost"],
        help="budget allocation mode for static-chain decoding",
    )
    parser.add_argument(
        "--method_id",
        type=str,
        default="vanilla_sd",
        help="method id written to unified JSONL",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print per-round details for each sample",
    )
    args = parser.parse_args()

    run_dataset_eval(
        sample_json=args.sample_json,
        dataset=args.dataset,
        target_token_budget=args.budget,
        max_new_tokens=args.max_new_tokens,
        condition_seed=args.seed,
        allocation_mode=args.allocation_mode,
        verbose_per_sample=args.verbose,
        output_jsonl=args.output_jsonl,
        method_id=args.method_id,
    )
