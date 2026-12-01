from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.gpu import assert_loaded_models_on_cuda, require_gpu


METHOD_MODULES = {
    "statespec": "edge_cloud_sim",
    "static_chain": "edge_cloud_baseline_static_chain",
    "goodspeed": "baselines.GOODSPEED",
    "dssd": "baselines.DSSD",
}

DECODE_FUNCTIONS = {
    "statespec": "edge_cloud_sim_decode",
    "static_chain": "edge_cloud_static_chain_decode",
    "goodspeed": "edge_cloud_goodspeed_decode",
    "dssd": "edge_cloud_dssd_decode",
}


def ensure_under_v3(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(V3_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Output must stay under {V3_ROOT}: {resolved}") from exc
    return resolved


def import_method_module(method: str):
    module_name = METHOD_MODULES[method]
    return __import__(module_name, fromlist=["*"])


def percentile(values: Iterable[float], percentile_value: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * percentile_value / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def seed_everything(module, seed: int) -> None:
    random.seed(seed)
    module.torch.manual_seed(seed)
    if module.torch.cuda.is_available():
        module.torch.cuda.manual_seed_all(seed)


def make_device_configs(module, run: Dict[str, Any]) -> List[Any]:
    from common_sim import DEFAULT_DEVICE_CONFIG_SPECS

    num_devices = int(run.get("num_devices", 4))
    network_scale = float(run.get("network_latency_scale", 1.0))
    straggler_scale = float(run.get("straggler_scale", 1.0))
    straggler_id = int(run.get("straggler_device_id", min(3, num_devices - 1)))
    base_specs = list(DEFAULT_DEVICE_CONFIG_SPECS)
    configs = []

    for idx in range(num_devices):
        spec = dict(base_specs[idx % len(base_specs)])
        cycle = idx // len(base_specs)
        spec["device_id"] = idx
        if cycle:
            spec["flops_tflops"] *= max(0.7, 1.0 - 0.04 * cycle)
            spec["bandwidth_gbps"] *= max(0.7, 1.0 - 0.03 * cycle)
            spec["latency_ms"] *= 1.0 + 0.05 * cycle

        spec["latency_ms"] *= network_scale
        if idx == straggler_id and straggler_scale != 1.0:
            spec["flops_tflops"] /= straggler_scale
            spec["bandwidth_gbps"] /= straggler_scale
            spec["latency_ms"] *= straggler_scale
            spec["drop_prob"] = min(
                0.45,
                spec.get("drop_prob", 0.08) * math.sqrt(straggler_scale),
            )
            spec["burst_prob"] = max(
                0.02,
                spec.get("burst_prob", 0.08) / math.sqrt(straggler_scale),
            )
        configs.append(module.DeviceSimConfig(**spec))
    return configs


def dictify(value: Any) -> Any:
    if is_dataclass(value):
        return {key: dictify(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): dictify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [dictify(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def serialize_round(
    method: str,
    run_id: str,
    sample_batch_idx: int,
    global_round_idx: int,
    round_state: Any,
) -> Dict[str, Any]:
    if method in {"statespec", "static_chain", "goodspeed"}:
        t_draft = dict(getattr(round_state, "t_draft", {}) or {})
        t_send = dict(getattr(round_state, "t_net_send", {}) or {})
        ready = {
            int(device_id): float(t_draft.get(device_id, 0.0))
            + float(t_send.get(device_id, 0.0))
            for device_id in set(t_draft) | set(t_send)
        }
        t_recv = dict(getattr(round_state, "t_net_recv", {}) or {})
        drafted = int(getattr(round_state, "budget_used", 0))
        accepted_value = getattr(round_state, "accepted_tokens", {}) or {}
        accepted = (
            int(sum(accepted_value.values()))
            if isinstance(accepted_value, dict)
            else int(accepted_value)
        )
        allocation = getattr(
            round_state,
            "allocated_nodes",
            getattr(round_state, "allocated_tokens", {}),
        )
        actual = getattr(
            round_state,
            "actual_nodes_built",
            getattr(round_state, "chain_length_per_device", {}),
        )
    elif method == "dssd":
        ready = {
            int(getattr(round_state.condition, "device_id", 0)): (
                float(round_state.t_draft) + float(round_state.t_up)
            )
        }
        t_draft = {next(iter(ready)): float(round_state.t_draft)}
        t_send = {next(iter(ready)): float(round_state.t_up)}
        t_recv = {next(iter(ready)): float(round_state.t_down)}
        drafted = int(round_state.drafted_tokens)
        accepted = int(round_state.accepted_tokens)
        allocation = {next(iter(ready)): int(round_state.gamma)}
        actual = {next(iter(ready)): drafted}
    else:
        raise ValueError(method)

    ready_values = list(ready.values())
    max_ready = max(ready_values) if ready_values else 0.0
    mean_ready = statistics.fmean(ready_values) if ready_values else 0.0
    conditions = getattr(round_state, "conditions", None)
    if conditions is None and hasattr(round_state, "condition"):
        conditions = {
            int(getattr(round_state.condition, "device_id", 0)): round_state.condition
        }

    return {
        "run_id": run_id,
        "method": method,
        "sample_batch_idx": sample_batch_idx,
        "local_round_idx": int(getattr(round_state, "round_idx", 0)),
        "global_round_idx": global_round_idx,
        "drafted_tokens": drafted,
        "accepted_tokens": accepted,
        "allocated_tokens": dictify(allocation),
        "actual_tokens": dictify(actual),
        "ready_time_by_device": dictify(ready),
        "max_ready_time": max_ready,
        "mean_ready_time": mean_ready,
        "ready_tail_gap": max_ready - mean_ready,
        "t_draft_by_device": dictify(t_draft),
        "t_send_by_device": dictify(t_send),
        "t_recv_by_device": dictify(t_recv),
        "t_verify": float(getattr(round_state, "t_verify", 0.0)),
        "t_round_total": float(getattr(round_state, "t_round_total", 0.0)),
        "conditions": dictify(conditions or {}),
    }


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_single_core_record(path: Path) -> Dict[str, Any]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) != 1:
        raise RuntimeError(f"Expected one core record in {path}, got {len(records)}")
    return records[0]


def reset_method_state(module, method: str) -> None:
    if method == "statespec":
        module._V3_POLICY_CACHE.clear()
        module._V3_OPTIMIZER_CACHE.clear()
    if module.torch.cuda.is_available():
        module.torch.cuda.empty_cache()


def invoke_dataset_eval(
    module,
    method: str,
    run: Dict[str, Any],
    core_output: Path,
) -> None:
    common = {
        "sample_json": str((PROJECT_ROOT / run["sample_json"]).resolve())
        if not Path(run["sample_json"]).is_absolute()
        else str(Path(run["sample_json"]).resolve()),
        "dataset": run.get("dataset", "gsm8k"),
        "max_new_tokens": int(run.get("max_new_tokens", 96)),
        "condition_seed": int(run.get("seed", 42)),
        "verbose_per_sample": bool(run.get("verbose", False)),
        "output_jsonl": str(core_output),
    }
    budget = int(run.get("budget", 40))

    if method == "statespec":
        module.run_dataset_eval(
            **common,
            target_token_budget=budget,
            confidence_threshold=float(run.get("threshold", 0.3)),
            allocate_mode=run.get("allocate_mode", "reward"),
            d_min=int(run.get("d_min", 1)),
            d_max=int(run.get("d_max", 8)),
            method_id=run.get("method_id", "statespec_v3"),
            latency_count_mode=run.get("latency_count_mode", "actual"),
            tree_width_mode=run.get("tree_width_mode", "fitted"),
            tree_constructor="v3",
            v3_policy_path=run.get("v3_policy_path"),
            v3_online_update=bool(run.get("v3_online_update", True)),
            v3_online_lr=float(run.get("v3_online_lr", 1e-3)),
            v3_online_steps=int(run.get("v3_online_steps", 1)),
            v3_online_max_examples=int(
                run.get("v3_online_max_examples", 256)
            ),
            v3_online_positive_weight=float(
                run.get("v3_online_positive_weight", 2.0)
            ),
            num_devices_override=None,
        )
    elif method == "static_chain":
        module.run_dataset_eval(
            **common,
            target_token_budget=budget,
            allocation_mode=run.get("allocation_mode", "equal"),
            method_id=run.get("method_id", "static_chain"),
        )
    elif method == "goodspeed":
        module.run_dataset_eval(
            **common,
            target_token_budget=budget,
            ema_alpha=float(run.get("ema_alpha", 0.3)),
        )
    elif method == "dssd":
        module.run_dataset_eval(
            **common,
            gamma=int(run.get("gamma", 10)),
            edge_flops=float(run.get("edge_flops", 100.0)),
            temperature=float(run.get("temperature", 0.7)),
            top_k=int(run.get("top_k", 10)),
            top_p=float(run.get("top_p", 0.0)),
        )
    else:
        raise ValueError(method)


def run_experiments(
    method: str,
    spec_path: Path,
    result_path: Path,
    trace_path: Path,
    min_free_mb: int,
    overwrite: bool,
) -> None:
    result_path = ensure_under_v3(result_path)
    trace_path = ensure_under_v3(trace_path)
    if overwrite:
        for path in (result_path, trace_path):
            if path.exists():
                path.unlink()

    with spec_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    runs = payload.get("runs", [])
    if not runs:
        raise ValueError(f"No runs in {spec_path}")
    for run in runs:
        if run.get("method", method) != method:
            raise ValueError(
                f"Run {run.get('run_id')} method does not match runner {method}"
            )

    gpu_preflight = require_gpu(min_free_mb=min_free_mb)
    module = import_method_module(method)
    assert_loaded_models_on_cuda(module)

    decode_name = DECODE_FUNCTIONS[method]
    original_decode = getattr(module, decode_name)

    for run_index, run in enumerate(runs):
        run_id = str(run["run_id"])
        print(
            f"RUN_START method={method} run={run_index + 1}/{len(runs)} "
            f"run_id={run_id}",
            flush=True,
        )
        reset_method_state(module, method)
        seed = int(run.get("seed", 42))
        seed_everything(module, seed)
        module.DEVICE_CONFIGS = make_device_configs(module, run)

        captured_rounds: List[Tuple[int, Any]] = []
        sample_batch_idx = 0

        def capture_decode(*args, **kwargs):
            nonlocal sample_batch_idx
            rounds, per_device_results, aggregate = original_decode(*args, **kwargs)
            captured_rounds.extend((sample_batch_idx, item) for item in rounds)
            sample_batch_idx += 1
            return rounds, per_device_results, aggregate

        setattr(module, decode_name, capture_decode)
        core_output = result_path.parent / "raw_core" / f"{run_id}.jsonl"
        core_output.parent.mkdir(parents=True, exist_ok=True)
        if core_output.exists():
            core_output.unlink()
        start = time.time()
        try:
            invoke_dataset_eval(module, method, run, core_output)
        finally:
            setattr(module, decode_name, original_decode)
        wall_seconds = time.time() - start

        trace_records = []
        for global_idx, (batch_idx, round_state) in enumerate(captured_rounds):
            trace_records.append(
                serialize_round(
                    method,
                    run_id,
                    batch_idx,
                    global_idx,
                    round_state,
                )
            )
        for trace_record in trace_records:
            append_jsonl(trace_path, trace_record)

        record = read_single_core_record(core_output)
        round_latencies = [
            item["t_round_total"] for item in trace_records
        ]
        tail_gaps = [item["ready_tail_gap"] for item in trace_records]
        max_ready = [item["max_ready_time"] for item in trace_records]
        mean_ready = [item["mean_ready_time"] for item in trace_records]
        record.update(
            {
                "run_id": run_id,
                "paper_method": run.get(
                    "paper_method",
                    run.get("method_id", method),
                ),
                "runner_method": method,
                "source_script": str(Path(__file__).relative_to(PROJECT_ROOT)),
                "spec_file": str(spec_path.resolve()),
                "num_devices_requested": int(run.get("num_devices", 4)),
                "network_latency_scale": float(
                    run.get("network_latency_scale", 1.0)
                ),
                "straggler_scale": float(run.get("straggler_scale", 1.0)),
                "straggler_device_id": int(
                    run.get(
                        "straggler_device_id",
                        min(3, int(run.get("num_devices", 4)) - 1),
                    )
                ),
                "paired_trace_seed": seed,
                "trace_rounds": len(trace_records),
                "p50_round_latency": percentile(round_latencies, 50),
                "p95_round_latency": percentile(round_latencies, 95),
                "avg_max_ready_time": (
                    statistics.fmean(max_ready) if max_ready else 0.0
                ),
                "avg_mean_ready_time": (
                    statistics.fmean(mean_ready) if mean_ready else 0.0
                ),
                "avg_ready_tail_gap": (
                    statistics.fmean(tail_gaps) if tail_gaps else 0.0
                ),
                "runner_wall_seconds": wall_seconds,
                "gpu_preflight": gpu_preflight,
                "runner_draft_model_path": getattr(
                    module, "draft_model_path", None
                ),
                "runner_target_model_path": getattr(
                    module, "target_model_path", None
                ),
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "run_config": run,
            }
        )
        append_jsonl(result_path, record)
        print(
            "RUN_DONE "
            + json.dumps(
                {
                    "run_id": run_id,
                    "goodput": record.get("goodput_accepted"),
                    "avg_round_latency": record.get("avg_round_latency"),
                    "acceptance_rate": record.get("acceptance_rate"),
                    "trace_rounds": len(trace_records),
                    "wall_seconds": wall_seconds,
                },
                ensure_ascii=True,
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated model-in-the-loop StateSpec paper sweeps"
    )
    parser.add_argument("--method", choices=sorted(METHOD_MODULES), required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--min_free_mb", type=int, default=8_000)
    parser.add_argument("--overwrite", action="store_true")
    # These are consumed by each method module during import through
    # common_sim.parse_model_path_args(). Keeping them in this parser lets the
    # shared runner select either canonical model pair without a wrapper.
    parser.add_argument(
        "--draft_model_path",
        type=str,
        default="./model/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument(
        "--target_model_path",
        type=str,
        default="./model/Qwen2.5-1.5B-Instruct",
    )
    args = parser.parse_args()
    run_experiments(
        method=args.method,
        spec_path=args.spec.resolve(),
        result_path=args.results,
        trace_path=args.traces,
        min_free_mb=args.min_free_mb,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
