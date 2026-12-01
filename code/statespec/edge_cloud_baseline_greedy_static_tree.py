"""
Edge-cloud baseline 4: FLOPS-proportional allocation + fixed draft tree.

This baseline keeps the same simulation frame as edge_cloud_sim.py:
- dynamic per-round device conditions,
- fixed target-side validation budget N_max,
- per-device draft/network/verify/return latency accounting,
- per-round goodput = accepted tokens / simulated round time.

Policies:
- system layer: split N_max across active devices in proportion to current
  effective FLOPS;
- generation layer: build a static draft tree with fixed depth and width.

The tree has no confidence pruning and no semantic/history controller. Its
shape is determined only by the allocated budget N_i and the fixed depth D:
width_i is the largest integer W whose full D-level tree fits within the
usable node budget. The builder never creates more than the usable draft-token
budget for a device. The root node is not counted as part of N_i.
"""

import argparse
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from common_sim import (
    append_jsonl,
    build_experiment_record,
    load_grouped_samples,
    summarize_sync_round_component_times,
)

from edge_cloud_baseline_greedy_dynamic_chain import flops_proportional_allocate
from edge_cloud_baseline_static_chain import (
    DEVICE_CONFIGS,
    DeviceSimConfig,
    DynamicConditionSimulator,
    PerDeviceConditions,
    compute_round_total_time,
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
    PAD_TOKEN_ID,
)


@dataclass
class StaticTreeDeviceState:
    device_id: int
    prompt_text: str
    generated_ids: torch.Tensor
    steps: int = 0
    finished: bool = False

    tree_nodes: list = field(default_factory=list)
    paths: list = field(default_factory=list)
    loop_counts: int = 0
    total_drafted: int = 0
    total_accepted: int = 0
    tree_node_counts: List[int] = field(default_factory=list)
    tree_depth_counts: List[int] = field(default_factory=list)
    tree_width_counts: List[int] = field(default_factory=list)

    round_allocated_nodes: int = 0
    round_tree_depth: int = 0
    round_tree_width: int = 0
    round_actual_nodes: int = 0
    round_num_paths: int = 0
    round_accepted_tokens: int = 0
    round_t_draft: float = 0.0
    round_t_net_send: float = 0.0
    round_t_net_recv: float = 0.0

    cumulative_sim_time: float = 0.0
    cumulative_draft_time: float = 0.0
    cumulative_net_send_time: float = 0.0
    cumulative_net_recv_time: float = 0.0


@dataclass
class StaticTreeRoundState:
    round_idx: int
    target_budget: int
    allocated_nodes: Dict[int, int]
    budget_used: int
    budget_utilization: float
    tree_depth_per_device: Dict[int, int]
    tree_width_per_device: Dict[int, int]
    actual_nodes_built: Dict[int, int]
    num_paths: Dict[int, int]
    accepted_tokens: Dict[int, int]
    reward_per_node: Dict[int, float]
    conditions: Dict[int, PerDeviceConditions]
    t_draft: Dict[int, float]
    t_net_send: Dict[int, float]
    t_net_recv: Dict[int, float]
    t_verify: float
    t_round_total: float
    total_accepted: int
    goodput: float
    fallback_device_ids: List[int]


def _full_tree_draft_nodes(width: int, depth: int) -> int:
    return sum(width ** level for level in range(1, depth + 1))


def derive_static_tree_width(allocated_nodes: int, fixed_tree_depth: int) -> int:
    if allocated_nodes <= 0 or fixed_tree_depth <= 0:
        return 0
    width = 1
    while _full_tree_draft_nodes(width + 1, fixed_tree_depth) <= allocated_nodes:
        width += 1
    return width


def build_fixed_draft_tree(
    draft_model,
    generated_ids: torch.Tensor,
    tree_depth: int,
    tree_width: int,
    max_draft_nodes: int,
    eos_token_id: int,
) -> list:
    tree_nodes = [
        {
            "token_id": -1,
            "prob": 1.0,
            "depth": 0,
            "parent_idx": -1,
            "children_indices": [],
            "sequence": generated_ids[0].clone(),
        }
    ]
    active_indices = [0]

    if tree_depth <= 0 or tree_width <= 0 or max_draft_nodes <= 0:
        return tree_nodes

    for depth_idx in range(tree_depth):
        if not active_indices or len(tree_nodes) - 1 >= max_draft_nodes:
            break

        batch_seqs = torch.stack([tree_nodes[i]["sequence"] for i in active_indices])
        with torch.no_grad():
            outputs = draft_model(batch_seqs)
            last_logits = outputs.logits[:, -1, :]

        probs = F.softmax(last_logits.float(), dim=-1)
        topk_probs, topk_ids = torch.topk(probs, k=tree_width, dim=-1)

        next_active = []
        for row_idx, node_idx in enumerate(active_indices):
            for child_idx in range(tree_width):
                if len(tree_nodes) - 1 >= max_draft_nodes:
                    break

                token_id = topk_ids[row_idx, child_idx].item()
                prob = topk_probs[row_idx, child_idx].item()
                new_idx = len(tree_nodes)
                child_token_tensor = torch.tensor(
                    [token_id], dtype=torch.long, device=device
                )
                new_sequence = torch.cat(
                    [tree_nodes[node_idx]["sequence"], child_token_tensor]
                )

                tree_nodes.append(
                    {
                        "token_id": token_id,
                        "prob": prob,
                        "depth": depth_idx + 1,
                        "parent_idx": node_idx,
                        "children_indices": [],
                        "sequence": new_sequence,
                    }
                )
                tree_nodes[node_idx]["children_indices"].append(new_idx)

                if token_id != eos_token_id:
                    next_active.append(new_idx)

        active_indices = next_active

    return tree_nodes


def enumerate_leaf_paths(tree_nodes: list) -> List[List[int]]:
    paths = []
    for idx, node in enumerate(tree_nodes):
        if idx == 0:
            continue
        if not node["children_indices"]:
            path_tokens = []
            cur = idx
            while cur != 0:
                path_tokens.append(tree_nodes[cur]["token_id"])
                cur = tree_nodes[cur]["parent_idx"]
            path_tokens.reverse()
            paths.append(path_tokens)
    return paths


def handle_fallback_devices(
    target_model,
    fallback_devices: List[StaticTreeDeviceState],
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


def multi_device_batch_verify_trees(
    target_model,
    active_devices: List[StaticTreeDeviceState],
) -> Dict[int, Tuple[int, List[int], torch.Tensor]]:
    flat_paths = []
    path_device_ids = []
    path_prompt_lens = []
    path_generated_ids = []

    for dev in active_devices:
        prompt_len = dev.generated_ids.shape[1]
        for path in dev.paths:
            flat_paths.append(path)
            path_device_ids.append(dev.device_id)
            path_prompt_lens.append(prompt_len)
            path_generated_ids.append(dev.generated_ids)

    total_paths = len(flat_paths)
    max_seq_len = max(
        path_prompt_lens[i] + len(flat_paths[i]) for i in range(total_paths)
    )

    batched_input_ids = []
    attention_masks = []
    for i in range(total_paths):
        seq = torch.cat(
            [
                path_generated_ids[i][0],
                torch.tensor(flat_paths[i], dtype=torch.long, device=device),
            ]
        )
        real_len = len(seq)
        pad_len = max_seq_len - real_len
        if pad_len > 0:
            seq = torch.cat(
                [
                    seq,
                    torch.full((pad_len,), PAD_TOKEN_ID, dtype=torch.long, device=device),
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

    with torch.no_grad():
        target_outputs = target_model(
            input_ids=torch.stack(batched_input_ids),
            attention_mask=torch.stack(attention_masks),
        )
    target_logits = target_outputs.logits

    path_accepted = []
    for i in range(total_paths):
        prompt_len = path_prompt_lens[i]
        path_tokens = flat_paths[i]
        preds = torch.argmax(
            target_logits[i, prompt_len - 1 : prompt_len - 1 + len(path_tokens), :],
            dim=-1,
        )

        accepted = 0
        for pos, token_id in enumerate(path_tokens):
            if token_id == preds[pos].item():
                accepted += 1
            else:
                break
        path_accepted.append(accepted)

    device_best: Dict[int, Dict] = {}
    for i, did in enumerate(path_device_ids):
        if did not in device_best or path_accepted[i] > device_best[did]["accepted"]:
            device_best[did] = {
                "accepted": path_accepted[i],
                "flat_idx": i,
                "path_tokens": flat_paths[i],
            }

    results = {}
    for did, best in device_best.items():
        prompt_len = path_prompt_lens[best["flat_idx"]]
        bonus_token = torch.argmax(
            target_logits[best["flat_idx"], prompt_len - 1 + best["accepted"], :]
        ).reshape(1, 1)
        results[did] = (best["accepted"], best["path_tokens"], bonus_token)

    return results


def edge_cloud_greedy_static_tree_decode(
    prompt_texts: List[str],
    target_model,
    draft_model,
    tokenizer,
    device_configs: List[DeviceSimConfig],
    target_token_budget: int = 200,
    cloud_flops: float = 100.0,
    draft_model_params: Optional[float] = None,
    target_model_params: Optional[float] = None,
    fixed_tree_depth: int = 3,
    max_new_tokens: int = 128,
    condition_seed: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[List[StaticTreeRoundState], List[Dict], Dict]:
    eos_token_id = tokenizer.eos_token_id
    num_devices = len(prompt_texts)
    assert num_devices == len(device_configs), (
        "prompt_texts length must match device_configs length"
    )

    if draft_model_params is None:
        draft_model_params = infer_model_param_count(draft_model)
    if target_model_params is None:
        target_model_params = infer_model_param_count(target_model)

    devices: List[StaticTreeDeviceState] = []
    for cfg in device_configs:
        input_ids = tokenizer.encode(
            prompt_texts[cfg.device_id], return_tensors="pt"
        ).to(device)
        devices.append(
            StaticTreeDeviceState(
                device_id=cfg.device_id,
                prompt_text=prompt_texts[cfg.device_id],
                generated_ids=input_ids.clone(),
            )
        )

    simulator = DynamicConditionSimulator(device_configs, seed=condition_seed)

    if verbose:
        print(
            f"\n--- FLOPS-proportional + fixed draft tree baseline "
            f"({num_devices} devices) ---"
        )
        print(f"System layer: N_max={target_token_budget} split by effective FLOPS")
        print(
            f"Simulation params: draft={draft_model_params / 1e9:.3f}B  "
            f"target={target_model_params / 1e9:.3f}B"
        )
        print(
            f"Generation layer: fixed depth D={fixed_tree_depth}, "
            "static width from complete-tree budget fit, no confidence pruning\n"
        )

    sim_rounds: List[StaticTreeRoundState] = []
    total_sim_time = 0.0
    total_target_calls = 0
    total_allocated_nodes_all = 0
    total_actual_nodes_all = 0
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
            budget_map = flops_proportional_allocate(
                target_token_budget, active_conditions, active_ids
            )

            active_tree_devices: List[StaticTreeDeviceState] = []
            fallback_devices: List[StaticTreeDeviceState] = []

            for dev in active_devs:
                dev.loop_counts += 1
                allocated = budget_map[dev.device_id]
                remaining_tokens = max(0, max_new_tokens - dev.steps)
                effective_allocated = min(allocated, remaining_tokens)
                width = derive_static_tree_width(effective_allocated, fixed_tree_depth)
                dev.round_allocated_nodes = allocated
                dev.round_tree_depth = fixed_tree_depth
                dev.round_tree_width = width
                dev.round_accepted_tokens = 0
                dev.round_t_draft = 0.0
                dev.round_t_net_send = 0.0
                dev.round_t_net_recv = 0.0

                if effective_allocated <= 0:
                    dev.tree_nodes = []
                    dev.paths = []
                    dev.round_actual_nodes = 0
                    dev.round_num_paths = 0
                    fallback_devices.append(dev)
                    continue

                tree_nodes = build_fixed_draft_tree(
                    draft_model,
                    dev.generated_ids,
                    tree_depth=fixed_tree_depth,
                    tree_width=width,
                    max_draft_nodes=effective_allocated,
                    eos_token_id=eos_token_id,
                )
                dev.tree_nodes = tree_nodes
                dev.paths = enumerate_leaf_paths(tree_nodes)
                dev.round_actual_nodes = len(tree_nodes) - 1
                dev.round_num_paths = len(dev.paths)
                actual_depth = max((n["depth"] for n in tree_nodes), default=0)

                dev.tree_node_counts.append(dev.round_actual_nodes)
                dev.tree_depth_counts.append(actual_depth)
                dev.tree_width_counts.append(width)
                dev.total_drafted += dev.round_actual_nodes

                if dev.paths:
                    active_tree_devices.append(dev)
                else:
                    fallback_devices.append(dev)

            if fallback_devices:
                handle_fallback_devices(target_model, fallback_devices, eos_token_id)

            per_device_t_draft: Dict[int, float] = {}
            per_device_t_net_send: Dict[int, float] = {}

            for dev in active_tree_devices:
                cond = active_conditions[dev.device_id]
                seq_len = dev.generated_ids.shape[1]
                t_d = compute_t_draft(
                    dev.round_actual_nodes,
                    draft_model_params,
                    seq_len,
                    cond.effective_flops,
                )
                t_s = compute_t_net_send(
                    1,
                    dev.round_actual_nodes,
                    cond.effective_bandwidth,
                    cond.latency_ms,
                )
                dev.round_t_draft = t_d
                dev.round_t_net_send = t_s
                per_device_t_draft[dev.device_id] = t_d
                per_device_t_net_send[dev.device_id] = t_s

            verify_results: Dict[int, Tuple[int, List[int], torch.Tensor]] = {}
            t_verify = 0.0
            if active_tree_devices:
                total_verify_tokens = sum(d.round_actual_nodes for d in active_tree_devices)
                cloud_max_seq_len = max(
                    d.generated_ids.shape[1] + d.round_actual_nodes
                    for d in active_tree_devices
                )
                t_verify = compute_t_verify(
                    target_model_params,
                    total_verify_tokens,
                    cloud_max_seq_len,
                    cloud_flops,
                )
                total_target_calls += 1
                verify_results = multi_device_batch_verify_trees(
                    target_model, active_tree_devices
                )

            per_device_t_net_recv: Dict[int, float] = {}
            round_accepted: Dict[int, int] = {}
            round_reward: Dict[int, float] = {}

            for dev in active_tree_devices:
                accepted, best_path_tokens, bonus_token = verify_results[dev.device_id]
                dev.total_accepted += accepted
                dev.round_accepted_tokens = accepted

                if accepted > 0:
                    accepted_tensor = torch.tensor(
                        [best_path_tokens[:accepted]],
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
                    1, dev.round_allocated_nodes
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
            for dev in active_tree_devices:
                dev.cumulative_sim_time += t_round

            round_total_accepted = sum(round_accepted.values())
            total_accepted_all += round_total_accepted
            total_allocated_nodes_all += sum(budget_map.values())
            actual_nodes_this_round = sum(
                d.round_actual_nodes for d in active_tree_devices
            )
            total_actual_nodes_all += actual_nodes_this_round
            goodput = round_total_accepted / t_round if t_round > 0 else 0.0
            sum_allocated = sum(budget_map.values())

            round_state = StaticTreeRoundState(
                round_idx=round_idx,
                target_budget=target_token_budget,
                allocated_nodes=dict(budget_map),
                budget_used=actual_nodes_this_round,
                budget_utilization=actual_nodes_this_round / max(1, sum_allocated),
                tree_depth_per_device={
                    d.device_id: d.round_tree_depth for d in active_tree_devices
                },
                tree_width_per_device={
                    d.device_id: d.round_tree_width for d in active_tree_devices
                },
                actual_nodes_built={
                    d.device_id: d.round_actual_nodes for d in active_tree_devices
                },
                num_paths={d.device_id: d.round_num_paths for d in active_tree_devices},
                accepted_tokens=dict(round_accepted),
                reward_per_node=dict(round_reward),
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
                flops_str = " ".join(
                    f"d{did}:{active_conditions[did].effective_flops:.2f}"
                    for did in sorted(budget_map)
                )
                alloc_str = " ".join(
                    f"d{did}:{budget_map[did]}" for did in sorted(budget_map)
                )
                width_str = " ".join(
                    f"d{did}:{round_state.tree_width_per_device.get(did, 0)}"
                    for did in sorted(budget_map)
                )
                nodes_str = " ".join(
                    f"d{did}:{round_state.actual_nodes_built.get(did, 0)}"
                    for did in sorted(budget_map)
                )
                acc_str = " ".join(
                    f"d{did}:{round_accepted.get(did, 0)}"
                    for did in sorted(budget_map)
                )
                print(
                    f"Round {round_idx:3d}  "
                    f"F=[{flops_str}]  "
                    f"N=[{alloc_str}] sum={sum_allocated}/{target_token_budget}  "
                    f"W=[{width_str}] nodes=[{nodes_str}]  acc=[{acc_str}]  "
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
        avg_tree_nodes = (
            sum(dev.tree_node_counts) / len(dev.tree_node_counts)
            if dev.tree_node_counts
            else 0.0
        )
        avg_tree_depth = (
            sum(dev.tree_depth_counts) / len(dev.tree_depth_counts)
            if dev.tree_depth_counts
            else 0.0
        )
        avg_tree_width = (
            sum(dev.tree_width_counts) / len(dev.tree_width_counts)
            if dev.tree_width_counts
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
                "avg_tree_nodes": avg_tree_nodes,
                "avg_tree_depth": avg_tree_depth,
                "avg_tree_width": avg_tree_width,
                "loop_counts": dev.loop_counts,
                "total_sim_time": dev.cumulative_sim_time,
            }
        )

    all_acceptance = [r["acceptance_rate"] for r in per_device_results]
    aggregate = {
        "baseline": "flops_proportional_static_tree",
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
        "fixed_tree_depth": fixed_tree_depth,
        "total_allocated_nodes_all": total_allocated_nodes_all,
        "avg_allocated_nodes_per_round": total_allocated_nodes_all
        / max(1, round_idx),
        "budget_utilization": total_actual_nodes_all
        / max(1, total_allocated_nodes_all),
        "avg_reward_per_node": total_accepted_all / max(1, total_allocated_nodes_all),
        "total_sim_time": total_sim_time,
        "avg_sim_time_per_round": total_sim_time / max(1, round_idx),
        "avg_goodput": total_accepted_all / max(1e-12, total_sim_time),
    }

    if verbose:
        print("\n" + "=" * 80)
        print("Per-device results: FLOPS-proportional + fixed draft tree")
        print("=" * 80)
        for r in per_device_results:
            print(f"\n--- device {r['device_id']} ---")
            print(f"Prompt: {r['prompt_text'][:40]}...")
            print(f"Generated: {r['final_text'][:100]}...")
            print(
                f"Acceptance: {r['acceptance_rate'] * 100:.2f}%  "
                f"draft/accepted: {r['total_drafted']}/{r['total_accepted']}  "
                f"avg nodes: {r['avg_tree_nodes']:.2f}  "
                f"avg depth: {r['avg_tree_depth']:.2f}  "
                f"avg width: {r['avg_tree_width']:.2f}"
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
            f"avg_reward/node={aggregate['avg_reward_per_node']:.4f}  "
            f"D={fixed_tree_depth}"
        )
        print(
            f"avg_acceptance={aggregate['avg_acceptance_rate'] * 100:.2f}%  "
            f"avg_goodput={aggregate['avg_goodput']:.2f} tok/s  "
            f"target_calls={aggregate['total_target_calls']}"
        )

    return sim_rounds, per_device_results, aggregate


def run_dataset_eval(
    sample_json: str,
    dataset: Optional[str] = None,
    target_token_budget: int = 40,
    fixed_tree_depth: int = 3,
    max_new_tokens: int = 128,
    condition_seed: int = 42,
    verbose_per_sample: bool = False,
    output_jsonl: Optional[str] = None,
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
    print("[Baseline 4] GSM8K FLOPS-proportional + fixed draft tree evaluation")
    print(f"  sample file: {sample_json}")
    print(f"  dataset: {dataset_name}")
    print(
        f"  devices={num_devices}  samples/device={group_size}  "
        f"total={num_groups * group_size}"
    )
    print(
        f"  N_max={target_token_budget}  D={fixed_tree_depth}  "
        f"max_new_tokens={max_new_tokens}"
    )
    print("=" * 80)

    per_device_acc_rates: Dict[int, List[float]] = {
        i: [] for i in range(num_devices)
    }
    per_device_sim_times: Dict[int, List[float]] = {
        i: [] for i in range(num_devices)
    }
    all_sim_rounds: List[StaticTreeRoundState] = []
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

        sim_rounds, per_device_results, aggregate = edge_cloud_greedy_static_tree_decode(
            prompt_texts,
            target_model,
            draft_model,
            tokenizer,
            device_configs=DEVICE_CONFIGS,
            cloud_flops=100.0,
            target_token_budget=target_token_budget,
            fixed_tree_depth=fixed_tree_depth,
            max_new_tokens=max_new_tokens,
            condition_seed=condition_seed,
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
    print("[Baseline 4] full summary")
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
        1, sum(sum(rs.allocated_nodes.values()) for rs in all_sim_rounds)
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
        "draft_model_params": infer_model_param_count(draft_model),
        "target_model_params": infer_model_param_count(target_model),
        "budget_utilization": overall_util,
        "total_sim_time": total_sim_time,
        "avg_sim_time_per_round": total_sim_time / max(1, len(all_sim_rounds)),
        "avg_goodput": overall_gp,
    }
    aggregate_record.update(summarize_sync_round_component_times(all_sim_rounds))
    record = build_experiment_record(
        method="flops_static_tree",
        dataset=str(dataset_name),
        sample_path=sample_json,
        draft_model_path=draft_model_path,
        target_model_path=target_model_path,
        num_draft_devices=num_devices,
        target_token_budget=target_token_budget,
        condition_seed=condition_seed,
        aggregate=aggregate_record,
        extra={"fixed_tree_depth": fixed_tree_depth},
    )
    append_jsonl(output_jsonl, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Baseline 4: FLOPS-proportional allocation + fixed draft tree"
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
        "--depth",
        type=int,
        default=4,
        help="fixed draft tree depth D",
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
        "--verbose",
        action="store_true",
        help="print per-round details for each sample",
    )
    args = parser.parse_args()

    run_dataset_eval(
        sample_json=args.sample_json,
        dataset=args.dataset,
        target_token_budget=args.budget,
        fixed_tree_depth=args.depth,
        max_new_tokens=args.max_new_tokens,
        condition_seed=args.seed,
        verbose_per_sample=args.verbose,
        output_jsonl=args.output_jsonl,
    )
