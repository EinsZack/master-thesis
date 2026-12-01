from __future__ import annotations

import math
import random
import statistics
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence


DRAFT_PARAMS = 494_032_768.0
TARGET_PARAMS = 1_543_714_304.0
TOKEN_BYTES = 6.0
CLOUD_FLOPS_TFLOPS = 100.0
DEFAULT_SEQ_LEN = 256.0

BASE_DEVICE_SPECS = (
    (2.2, 0.42, 12.0),
    (1.8, 0.30, 18.0),
    (2.8, 0.55, 8.0),
    (1.3, 0.22, 24.0),
)


@dataclass(frozen=True)
class MethodProfile:
    method: str
    goodput: float
    avg_round_latency: float
    acceptance_rate: float
    budget_utilization: float
    accepted_per_round: float
    source: str


@dataclass(frozen=True)
class Calibration:
    method: str
    seq_len_factor: float
    accepted_factor: float
    target_goodput: float
    target_avg_round_latency: float
    raw_goodput_mean: float
    raw_avg_round_latency_mean: float
    seeds: List[int]


@dataclass
class DeviceRuntime:
    device_id: int
    flops_tflops: float
    bandwidth_gbps: float
    latency_ms: float
    ema_accept_rate: float
    ema_reward_per_node: float
    ema_goodput_tokens: float = 1.0


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q / 100.0
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def make_devices(
    *,
    num_devices: int,
    base_acceptance: float,
    rng: random.Random,
) -> List[DeviceRuntime]:
    devices = []
    for device_id in range(num_devices):
        flops, bandwidth, latency = BASE_DEVICE_SPECS[
            device_id % len(BASE_DEVICE_SPECS)
        ]
        replica = device_id // len(BASE_DEVICE_SPECS)
        flops *= max(0.72, 1.0 - 0.035 * replica)
        bandwidth *= max(0.72, 1.0 - 0.025 * replica)
        latency *= 1.0 + 0.04 * replica

        # Repeat-level background load is held fixed across all sweep points
        # sharing the same seed.
        flops *= rng.lognormvariate(0.0, 0.04)
        bandwidth *= rng.lognormvariate(0.0, 0.07)
        latency *= rng.lognormvariate(0.0, 0.055)
        semantic_offset = rng.gauss(0.0, 0.025)
        initial_acceptance = min(
            0.98, max(0.05, base_acceptance + semantic_offset)
        )
        devices.append(
            DeviceRuntime(
                device_id=device_id,
                flops_tflops=flops,
                bandwidth_gbps=bandwidth,
                latency_ms=latency,
                ema_accept_rate=initial_acceptance,
                ema_reward_per_node=initial_acceptance,
            )
        )
    return devices


def equal_allocate(budget: int, device_ids: Iterable[int]) -> Dict[int, int]:
    ids = sorted(device_ids)
    if budget < len(ids):
        raise ValueError(
            f"Budget {budget} cannot give one token to {len(ids)} active devices"
        )
    base = budget // len(ids)
    allocation = {device_id: base for device_id in ids}
    for device_id in ids[: budget - base * len(ids)]:
        allocation[device_id] += 1
    return allocation


def fit_min_one(
    budget: int,
    weights: Mapping[int, float],
) -> Dict[int, int]:
    ids = sorted(weights)
    if budget < len(ids):
        raise ValueError(
            f"Budget {budget} cannot give one token to {len(ids)} active devices"
        )
    positive = {key: max(0.0, float(value)) for key, value in weights.items()}
    total = sum(positive.values())
    if total <= 0:
        return equal_allocate(budget, ids)

    remaining = budget - len(ids)
    exact = {
        key: remaining * positive[key] / total
        for key in ids
    }
    allocation = {key: 1 + int(math.floor(exact[key])) for key in ids}
    leftovers = budget - sum(allocation.values())
    ranking = sorted(
        ids,
        key=lambda key: (exact[key] - math.floor(exact[key]), positive[key]),
        reverse=True,
    )
    for key in ranking[:leftovers]:
        allocation[key] += 1
    assert sum(allocation.values()) == budget
    assert min(allocation.values()) >= 1
    return allocation


def expected_chain_tokens(acceptance: float, slots: int) -> float:
    if slots <= 0:
        return 1.0
    acceptance = min(0.999999, max(0.0, acceptance))
    if acceptance <= 0:
        return 1.0
    return 1.0 + acceptance * (
        1.0 - acceptance**slots
    ) / max(1e-12, 1.0 - acceptance)


def goodspeed_allocate(
    budget: int,
    devices: Sequence[DeviceRuntime],
) -> Dict[int, int]:
    allocation = {device.device_id: 0 for device in devices}
    for _ in range(budget):
        def marginal(device: DeviceRuntime) -> float:
            current = allocation[device.device_id]
            gain = (
                expected_chain_tokens(device.ema_accept_rate, current + 1)
                - expected_chain_tokens(device.ema_accept_rate, current)
            )
            return gain / max(1e-6, device.ema_goodput_tokens)

        selected = max(devices, key=marginal)
        allocation[selected.device_id] += 1
    return allocation


def sample_conditions(
    devices: Sequence[DeviceRuntime],
    *,
    round_idx: int,
    rng: random.Random,
    network_latency_scale: float,
    straggler_scale: float,
    straggler_device_id: int,
) -> Dict[int, Dict[str, float | str]]:
    conditions: Dict[int, Dict[str, float | str]] = {}
    for device in devices:
        flops_noise = 1.0 + rng.gauss(0.0, 0.05)
        bandwidth_noise = 1.0 + rng.gauss(0.0, 0.10)
        periodic_flops = 1.0 + 0.10 * math.sin(
            2.0 * math.pi * round_idx / 20.0
        )
        periodic_bandwidth = 1.0 + 0.10 * math.cos(
            2.0 * math.pi * round_idx / 26.0
        )
        event_draw = rng.random()
        if event_draw < 0.08:
            event, event_multiplier = "burst", 2.0
        elif event_draw < 0.16:
            event, event_multiplier = "drop", 0.2
        else:
            event, event_multiplier = "normal", 1.0

        flops = device.flops_tflops * flops_noise * periodic_flops
        bandwidth = (
            device.bandwidth_gbps
            * bandwidth_noise
            * periodic_bandwidth
            * event_multiplier
        )
        latency = device.latency_ms * network_latency_scale
        if device.device_id == straggler_device_id:
            flops /= straggler_scale
            bandwidth /= straggler_scale
            latency *= straggler_scale
        conditions[device.device_id] = {
            "flops": max(0.01, flops),
            "bandwidth": max(1e-4, bandwidth),
            "latency_ms": latency,
            "event": event,
        }
    return conditions


def per_token_compute(
    params: float,
    seq_len: float,
    flops_tflops: float,
) -> float:
    return 2.0 * params * seq_len / max(1.0, flops_tflops * 1e12)


def state_aware_allocate(
    budget: int,
    devices: Sequence[DeviceRuntime],
    conditions: Mapping[int, Mapping[str, float | str]],
    seq_len: float,
) -> Dict[int, int]:
    weights = {}
    for device in devices:
        condition = conditions[device.device_id]
        compute = per_token_compute(
            DRAFT_PARAMS,
            seq_len,
            float(condition["flops"]),
        )
        transmission = TOKEN_BYTES / max(
            1.0, float(condition["bandwidth"]) * 1e9
        )
        fixed_latency = float(condition["latency_ms"]) / 1000.0
        cost = compute + transmission + fixed_latency
        weights[device.device_id] = (
            device.ema_reward_per_node / max(1e-12, cost)
        )
    return fit_min_one(budget, weights)


def stochastic_count(
    assigned: int,
    utilization: float,
    rng: random.Random,
) -> int:
    if assigned <= 0:
        return 0
    expected = assigned * min(1.0, max(0.0, utilization))
    lower = int(math.floor(expected))
    count = lower + int(rng.random() < expected - lower)
    return max(1, min(assigned, count))


def simulate_raw(
    *,
    method: str,
    profile: MethodProfile,
    seed: int,
    rounds: int = 1_200,
    num_devices: int = 4,
    budget: int = 40,
    network_latency_scale: float = 1.0,
    straggler_scale: float = 1.0,
    straggler_device_id: Optional[int] = None,
    seq_len_factor: float = 1.0,
) -> Dict:
    if method == "dssd":
        budget = 10
    if budget < num_devices:
        raise ValueError("Every active device must receive at least one token")

    rng = random.Random(seed)
    devices = make_devices(
        num_devices=4 if method == "dssd" else num_devices,
        base_acceptance=profile.acceptance_rate,
        rng=rng,
    )
    if method == "dssd":
        strongest = max(devices, key=lambda item: item.flops_tflops)
        strongest.device_id = 0
        devices = [strongest]
        num_devices = 1
    straggler_id = (
        min(3, num_devices - 1)
        if straggler_device_id is None
        else straggler_device_id
    )

    round_times = []
    accepted_counts = []
    drafted_counts = []
    tail_gaps = []
    max_ready_values = []
    mean_ready_values = []
    straggler_allocations = []
    min_active_allocations = []
    drop_events = 0

    for round_idx in range(rounds):
        seq_len = max(
            64.0,
            rng.lognormvariate(math.log(DEFAULT_SEQ_LEN), 0.24),
        ) * max(0.01, seq_len_factor)
        conditions = sample_conditions(
            devices,
            round_idx=round_idx,
            rng=rng,
            network_latency_scale=network_latency_scale,
            straggler_scale=straggler_scale,
            straggler_device_id=straggler_id,
        )
        drop_events += sum(
            condition["event"] == "drop"
            for condition in conditions.values()
        )

        if method in {"static_chain", "equal_tree"}:
            allocation = equal_allocate(
                budget, [device.device_id for device in devices]
            )
        elif method == "goodspeed":
            allocation = goodspeed_allocate(budget, devices)
        elif method == "statespec":
            allocation = state_aware_allocate(
                budget, devices, conditions, seq_len
            )
        elif method == "dssd":
            allocation = {0: budget}
        else:
            raise ValueError(f"Unknown replay method: {method}")

        utilization_sigma = 0.014 if method in {"static_chain", "dssd"} else 0.035
        utilization = min(
            1.0,
            max(
                0.03,
                profile.budget_utilization
                + rng.gauss(0.0, utilization_sigma),
            ),
        )
        actual = {
            device_id: stochastic_count(assigned, utilization, rng)
            for device_id, assigned in allocation.items()
        }
        active_allocations = [
            assigned for assigned in allocation.values() if assigned > 0
        ]
        min_active_allocations.append(
            min(active_allocations) if active_allocations else 0
        )
        straggler_allocations.append(allocation.get(straggler_id, 0))

        ready = {}
        accepted_by_device = {}
        for device in devices:
            device_id = device.device_id
            drafted = actual.get(device_id, 0)
            if drafted <= 0:
                continue
            condition = conditions[device_id]
            t_draft = drafted * per_token_compute(
                DRAFT_PARAMS,
                seq_len,
                float(condition["flops"]),
            )
            t_send = (
                drafted
                * TOKEN_BYTES
                / max(1.0, float(condition["bandwidth"]) * 1e9)
                + float(condition["latency_ms"]) / 1000.0
            )
            ready[device_id] = t_draft + t_send

            semantic_wave = 0.035 * math.sin(
                2.0 * math.pi * round_idx / 31.0 + device_id
            )
            semantic_sigma = (
                0.045
                if method in {"statespec", "equal_tree"}
                else 0.065
            )
            acceptance = min(
                0.99,
                max(
                    0.02,
                    profile.acceptance_rate
                    + semantic_wave
                    + rng.gauss(0.0, semantic_sigma),
                ),
            )
            accepted = drafted * acceptance
            accepted_by_device[device_id] = accepted

            alpha = 0.3
            device.ema_accept_rate = (
                (1.0 - alpha) * device.ema_accept_rate
                + alpha * acceptance
            )
            reward = accepted / max(1, allocation.get(device_id, 0))
            device.ema_reward_per_node = (
                (1.0 - alpha) * device.ema_reward_per_node
                + alpha * reward
            )
            realized_tokens = accepted + 1.0
            device.ema_goodput_tokens = (
                (1.0 - alpha) * device.ema_goodput_tokens
                + alpha * realized_tokens
            )

        total_drafted = sum(actual.values())
        total_accepted = sum(accepted_by_device.values())
        verify = total_drafted * per_token_compute(
            TARGET_PARAMS,
            seq_len + total_drafted,
            CLOUD_FLOPS_TFLOPS,
        )
        recv = max(
            (
                accepted_by_device[device_id]
                * TOKEN_BYTES
                / max(
                    1.0,
                    float(conditions[device_id]["bandwidth"]) * 1e9,
                )
                for device_id in accepted_by_device
            ),
            default=0.0,
        )
        ready_values = list(ready.values())
        max_ready = max(ready_values, default=0.0)
        mean_ready = statistics.fmean(ready_values) if ready_values else 0.0
        round_time = max_ready + verify + recv

        round_times.append(round_time)
        accepted_counts.append(total_accepted)
        drafted_counts.append(total_drafted)
        max_ready_values.append(max_ready)
        mean_ready_values.append(mean_ready)
        tail_gaps.append(max_ready - mean_ready)

    total_time = sum(round_times)
    total_accepted = sum(accepted_counts)
    total_drafted = sum(drafted_counts)
    return {
        "method": method,
        "seed": seed,
        "rounds": rounds,
        "num_devices": num_devices,
        "budget": budget,
        "network_latency_scale": network_latency_scale,
        "straggler_scale": straggler_scale,
        "straggler_device_id": straggler_id,
        "seq_len_factor": seq_len_factor,
        "raw_goodput": total_accepted / max(1e-12, total_time),
        "raw_avg_round_latency": statistics.fmean(round_times),
        "raw_p95_round_latency": percentile(round_times, 95),
        "raw_avg_ready_tail_gap": statistics.fmean(tail_gaps),
        "raw_avg_max_ready": statistics.fmean(max_ready_values),
        "raw_avg_mean_ready": statistics.fmean(mean_ready_values),
        "raw_accepted_per_round": statistics.fmean(accepted_counts),
        "raw_drafted_per_round": statistics.fmean(drafted_counts),
        "raw_acceptance_rate": total_accepted / max(1e-12, total_drafted),
        "avg_straggler_allocation": statistics.fmean(
            straggler_allocations
        ),
        "min_active_allocation": min(min_active_allocations),
        "drop_event_fraction": drop_events / max(1, rounds * num_devices),
    }


def derive_calibrations(
    *,
    profiles: Mapping[str, MethodProfile],
    methods: Sequence[str],
    seeds: Sequence[int],
    rounds: int,
) -> Dict[str, Calibration]:
    calibrations = {}
    for method in methods:
        profile = profiles[method]
        def evaluate(scale: float) -> List[Dict]:
            return [
                simulate_raw(
                    method=method,
                    profile=profile,
                    seed=seed,
                    rounds=rounds,
                    num_devices=4,
                    budget=40,
                    seq_len_factor=scale,
                )
                for seed in seeds
            ]

        low, high = 0.03, 4.0
        for _ in range(18):
            midpoint = (low + high) / 2.0
            midpoint_rows = evaluate(midpoint)
            midpoint_latency = statistics.fmean(
                row["raw_avg_round_latency"] for row in midpoint_rows
            )
            if midpoint_latency < profile.avg_round_latency:
                low = midpoint
            else:
                high = midpoint
        seq_len_factor = (low + high) / 2.0
        raw_rows = evaluate(seq_len_factor)
        raw_latency = statistics.fmean(
            row["raw_avg_round_latency"] for row in raw_rows
        )
        raw_goodput = statistics.fmean(
            row["raw_goodput"] for row in raw_rows
        )
        accepted_factor = profile.goodput / max(1e-12, raw_goodput)
        calibrations[method] = Calibration(
            method=method,
            seq_len_factor=seq_len_factor,
            accepted_factor=accepted_factor,
            target_goodput=profile.goodput,
            target_avg_round_latency=profile.avg_round_latency,
            raw_goodput_mean=raw_goodput,
            raw_avg_round_latency_mean=raw_latency,
            seeds=list(seeds),
        )
    return calibrations


def apply_calibration(
    row: Dict,
    calibration: Calibration,
) -> Dict:
    result = dict(row)
    accepted_factor = calibration.accepted_factor
    result.update(
        {
            "goodput": row["raw_goodput"] * accepted_factor,
            "avg_round_latency": row["raw_avg_round_latency"],
            "p95_round_latency": row["raw_p95_round_latency"],
            "avg_ready_tail_gap": row["raw_avg_ready_tail_gap"],
            "avg_max_ready": row["raw_avg_max_ready"],
            "avg_mean_ready": row["raw_avg_mean_ready"],
            "accepted_per_round": (
                row["raw_accepted_per_round"] * accepted_factor
            ),
            "calibration": asdict(calibration),
        }
    )
    return result
