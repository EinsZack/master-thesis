"""
Edge-cloud baseline 3: FLOPS-proportional greedy allocation + dynamic chain.

This baseline keeps the same simulation frame and device-side dynamic chain
decoding as edge_cloud_baseline_dynamic_chain.py. The system layer is changed:
each round splits the fixed target validation budget N_max across active draft
devices in proportion to their current effective FLOPS.
"""

import argparse
import time
from typing import Dict, List, Optional, Tuple

import torch
from common_sim import (
    append_jsonl,
    build_experiment_record,
    load_grouped_samples,
    summarize_sync_round_component_times,
)

from edge_cloud_baseline_dynamic_chain import build_dynamic_draft_chain
from edge_cloud_baseline_static_chain import (
    DEVICE_CONFIGS,
    ChainDeviceState,
    ChainRoundState,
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
    handle_fallback_devices,
    infer_model_param_count,
    multi_device_batch_verify_chains,
    target_model_path,
    target_model,
    tokenizer,
)


def flops_proportional_allocate(
    target_budget: int,
    conditions: Dict[int, PerDeviceConditions],
    device_ids: List[int],
) -> Dict[int, int]:
    if not device_ids:
        return {}

    total_flops = sum(max(0.0, conditions[did].effective_flops) for did in device_ids)
    if total_flops <= 0:
        base = target_budget // len(device_ids)
        result = {did: base for did in device_ids}
        for did in sorted(device_ids)[: target_budget - base * len(device_ids)]:
            result[did] += 1
        return result

    raw = {
        did: target_budget * max(0.0, conditions[did].effective_flops) / total_flops
        for did in device_ids
    }
    result = {did: int(raw[did]) for did in device_ids}
    remainder = target_budget - sum(result.values())

    # Give leftover tokens to devices with the largest fractional remainders.
    ranked = sorted(
        device_ids,
        key=lambda did: (raw[did] - result[did], conditions[did].effective_flops, -did),
        reverse=True,
    )
    for did in ranked[:remainder]:
        result[did] += 1

    return result


def edge_cloud_greedy_dynamic_chain_decode(
    prompt_texts: List[str],
    target_model,
    draft_model,
    tokenizer,
    device_configs: List[DeviceSimConfig],
    target_token_budget: int = 200,
    cloud_flops: float = 100.0,
    draft_model_params: Optional[float] = None,
    target_model_params: Optional[float] = None,
    confidence_threshold: float = 0.5,
    max_new_tokens: int = 128,
    condition_seed: Optional[int] = None,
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

    if verbose:
        print(
            f"\n--- FLOPS-proportional + dynamic chain baseline "
            f"({num_devices} devices) ---"
        )
        print(f"System layer: N_max={target_token_budget} split by effective FLOPS")
        print(
            f"Simulation params: draft={draft_model_params / 1e9:.3f}B  "
            f"target={target_model_params / 1e9:.3f}B"
        )
        print(
            f"Generation layer: dynamic greedy chain, max_K_i=N_i, "
            f"threshold={confidence_threshold}\n"
        )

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
            budget_map = flops_proportional_allocate(
                target_token_budget, active_conditions, active_ids
            )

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

                drafted_tokens = build_dynamic_draft_chain(
                    draft_model,
                    dev.generated_ids,
                    max_chain_length=allocated,
                    confidence_threshold=confidence_threshold,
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
                budget_utilization=actual_tokens_this_round / max(1, sum_allocated),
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
                flops_str = " ".join(
                    f"d{did}:{active_conditions[did].effective_flops:.2f}"
                    for did in sorted(budget_map)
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
                    f"F=[{flops_str}]  "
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
        "baseline": "flops_proportional_dynamic_chain",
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
        "confidence_threshold": confidence_threshold,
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
        print("Per-device results: FLOPS-proportional + dynamic chain")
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
            f"avg_reward/token={aggregate['avg_reward_per_token']:.4f}  "
            f"threshold={confidence_threshold}"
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
    confidence_threshold: float = 0.5,
    max_new_tokens: int = 128,
    condition_seed: int = 42,
    verbose_per_sample: bool = False,
    output_jsonl: Optional[str] = None,
    method_id: str = "flops_dynamic_chain",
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
    print("[Baseline 3] GSM8K FLOPS-proportional + dynamic chain evaluation")
    print(f"  sample file: {sample_json}")
    print(f"  dataset: {dataset_name}")
    print(
        f"  devices={num_devices}  samples/device={group_size}  "
        f"total={num_groups * group_size}"
    )
    print(
        f"  N_max={target_token_budget}  threshold={confidence_threshold}  "
        f"max_new_tokens={max_new_tokens}"
    )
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

        sim_rounds, per_device_results, aggregate = (
            edge_cloud_greedy_dynamic_chain_decode(
                prompt_texts,
                target_model,
                draft_model,
                tokenizer,
                device_configs=DEVICE_CONFIGS,
                cloud_flops=100.0,
                target_token_budget=target_token_budget,
                confidence_threshold=confidence_threshold,
                max_new_tokens=max_new_tokens,
                condition_seed=condition_seed,
                verbose=verbose_per_sample,
            )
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
    print("[Baseline 3] full summary")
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
        "draft_model_params": infer_model_param_count(draft_model),
        "target_model_params": infer_model_param_count(target_model),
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
        extra={"confidence_threshold": confidence_threshold},
    )
    append_jsonl(output_jsonl, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Baseline 3: FLOPS-proportional allocation + dynamic chain decoding"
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
        "--threshold",
        type=float,
        default=0.5,
        help="draft top-1 confidence threshold for dynamic chain truncation",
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
    parser.add_argument(
        "--method_id",
        type=str,
        default="flops_dynamic_chain",
        help="method id written to unified JSONL",
    )
    args = parser.parse_args()

    run_dataset_eval(
        sample_json=args.sample_json,
        dataset=args.dataset,
        target_token_budget=args.budget,
        confidence_threshold=args.threshold,
        max_new_tokens=args.max_new_tokens,
        condition_seed=args.seed,
        verbose_per_sample=args.verbose,
        output_jsonl=args.output_jsonl,
        method_id=args.method_id,
    )
