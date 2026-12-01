import argparse
import json
import os
import subprocess
from typing import Dict, List, Optional, Tuple

import torch


DEFAULT_DRAFT_MODEL_PATH = "./model/Qwen2.5-0.5B-Instruct"
DEFAULT_TARGET_MODEL_PATH = "./model/Qwen2.5-1.5B-Instruct"
COMPUTE_TIME_SCALE = 1.0
TOKEN_TRANSFER_BYTES = 6.0


DEFAULT_DEVICE_CONFIG_SPECS = (
    {
        "device_id": 0,
        "flops_tflops": 2.2,
        "bandwidth_gbps": 0.42,
        "latency_ms": 12.0,
        "drop_prob": 0.08,
        "burst_prob": 0.08,
    },
    {
        "device_id": 1,
        "flops_tflops": 1.8,
        "bandwidth_gbps": 0.30,
        "latency_ms": 18.0,
        "drop_prob": 0.08,
        "burst_prob": 0.08,
    },
    {
        "device_id": 2,
        "flops_tflops": 2.8,
        "bandwidth_gbps": 0.55,
        "latency_ms": 8.0,
        "drop_prob": 0.08,
        "burst_prob": 0.08,
    },
    {
        "device_id": 3,
        "flops_tflops": 1.3,
        "bandwidth_gbps": 0.22,
        "latency_ms": 24.0,
        "drop_prob": 0.08,
        "burst_prob": 0.08,
    },
)


def infer_model_param_count(model) -> float:
    cached = getattr(model, "_statespec_param_count", None)
    if cached is not None:
        return float(cached)

    if hasattr(model, "num_parameters"):
        param_count = float(model.num_parameters())
    else:
        param_count = float(sum(p.numel() for p in model.parameters()))

    try:
        setattr(model, "_statespec_param_count", param_count)
    except Exception:
        pass
    return param_count


def select_available_gpu() -> Optional[int]:
    if not torch.cuda.is_available():
        return None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return 0

    gpu_info = []
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            index, memory_free, memory_total = map(int, parts)
        except ValueError:
            continue
        gpu_info.append((index, memory_free, memory_total))

    if not gpu_info:
        return 0
    return max(gpu_info, key=lambda x: (x[1] / max(1, x[2]), x[1]))[0]


def select_torch_device() -> str:
    gpu_index = select_available_gpu()
    if gpu_index is not None:
        return f"cuda:{gpu_index}"
    if os.environ.get("STATESPEC_ALLOW_CPU", "0").lower() in {"1", "true", "yes"}:
        return "cpu"
    raise RuntimeError(
        "CUDA is not available to this process. Refusing to run on CPU. "
        "Run outside the sandbox / with GPU access, or set STATESPEC_ALLOW_CPU=1 "
        "only for intentional CPU debugging."
    )


def parse_model_path_args(
    default_draft_model_path: str = DEFAULT_DRAFT_MODEL_PATH,
    default_target_model_path: str = DEFAULT_TARGET_MODEL_PATH,
) -> Tuple[str, str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--draft_model_path", type=str, default=default_draft_model_path)
    parser.add_argument("--target_model_path", type=str, default=default_target_model_path)
    args, _ = parser.parse_known_args()
    return args.draft_model_path, args.target_model_path


def model_name_from_path(path: str) -> str:
    normalized = os.path.normpath(path)
    return os.path.basename(normalized)


def _load_json_or_jsonl(path: str):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _normalize_humaneval_item(item: Dict, idx: int) -> Dict:
    task_id = item.get("task_id", idx)
    prompt = item.get("prompt") or item.get("question")
    if prompt is None:
        raise ValueError("HumanEval item must contain a 'prompt' field")
    return {
        "idx": task_id,
        "question": prompt,
        "answer": item.get("canonical_solution", item.get("answer", "")),
        "task_id": task_id,
    }


def load_grouped_samples(
    sample_path: str,
    num_devices: int,
    dataset: Optional[str] = None,
) -> Tuple[Dict, List[List[Dict]]]:
    """
    Load existing grouped GSM8K-style JSON or HumanEval JSON/JSONL and return
    the common {"meta", "groups"} shape used by the decoding scripts.

    For ungrouped HumanEval, samples are assigned round-robin to draft devices.
    If the count is not divisible by num_devices, the tail is dropped so every
    device has the same group_size for synchronous multi-device evaluation.
    """
    raw = _load_json_or_jsonl(sample_path)

    if isinstance(raw, dict) and "groups" in raw and "meta" in raw:
        meta = dict(raw["meta"])
        meta.setdefault("dataset", dataset or meta.get("source", "gsm8k"))
        return meta, raw["groups"]

    if isinstance(raw, dict) and "data" in raw:
        raw = raw["data"]
    if not isinstance(raw, list):
        raise ValueError(f"Unsupported sample file format: {sample_path}")

    dataset_name = dataset or "humaneval"
    if dataset_name.lower() not in {"humaneval", "human_eval", "code"}:
        raise ValueError(
            "Ungrouped sample files are currently supported for HumanEval-style data"
        )

    samples = [_normalize_humaneval_item(item, idx) for idx, item in enumerate(raw)]
    groups = [[] for _ in range(num_devices)]
    usable = (len(samples) // num_devices) * num_devices
    for pos, sample in enumerate(samples[:usable]):
        groups[pos % num_devices].append(sample)

    group_size = len(groups[0]) if groups else 0
    meta = {
        "total": usable,
        "num_groups": num_devices,
        "group_size": group_size,
        "source": "humaneval",
        "dataset": "humaneval",
        "dropped": len(samples) - usable,
    }
    return meta, groups


def append_jsonl(path: Optional[str], record: Dict) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize_sync_round_component_times(rounds: List) -> Dict[str, float]:
    if not rounds:
        return {
            "avg_draft_time_per_round": 0.0,
            "avg_transmission_time_per_round": 0.0,
            "avg_verification_time_per_round": 0.0,
        }

    draft_total = 0.0
    transmission_total = 0.0
    verify_total = 0.0
    for round_state in rounds:
        t_draft = getattr(round_state, "t_draft", {}) or {}
        t_send = getattr(round_state, "t_net_send", {}) or {}
        t_recv = getattr(round_state, "t_net_recv", {}) or {}
        draft_total += max(t_draft.values()) if t_draft else 0.0
        transmission_total += (
            (max(t_send.values()) if t_send else 0.0)
            + (max(t_recv.values()) if t_recv else 0.0)
        )
        verify_total += float(getattr(round_state, "t_verify", 0.0))

    denom = float(len(rounds))
    return {
        "avg_draft_time_per_round": draft_total / denom,
        "avg_transmission_time_per_round": transmission_total / denom,
        "avg_verification_time_per_round": verify_total / denom,
    }


def build_experiment_record(
    *,
    method: str,
    dataset: str,
    sample_path: str,
    draft_model_path: str,
    target_model_path: str,
    num_draft_devices: int,
    target_token_budget: int,
    condition_seed: int,
    aggregate: Dict,
    extra: Optional[Dict] = None,
) -> Dict:
    total_sim_time = float(aggregate.get("total_sim_time", 0.0))
    total_accepted = float(aggregate.get("total_accepted_all", 0.0))
    total_rounds = float(aggregate.get("total_rounds", 0.0))
    goodput_accepted = (
        float(aggregate.get("avg_goodput", 0.0))
        if "avg_goodput" in aggregate
        else total_accepted / max(1e-12, total_sim_time)
    )

    display_method = {
        "vanilla_sd": "vanilla SD",
        "dssd": "DSSD",
        "dsi": "DSI",
        "goodspeed": "GOODSPEED",
        "statespec": "StateSpec",
    }.get(method, method)

    record = {
        "dataset": dataset,
        "draft_model_params": float(aggregate.get("draft_model_params", 0.0)),
        "target_model_params": float(aggregate.get("target_model_params", 0.0)),
        "method": display_method,
        "goodput_accepted": goodput_accepted,
        "total_sim_time": total_sim_time,
        "total_accepted": int(total_accepted),
        "total_rounds": int(total_rounds),
        "avg_draft_time_per_round": float(
            aggregate.get("avg_draft_time_per_round", 0.0)
        ),
        "avg_transmission_time_per_round": float(
            aggregate.get("avg_transmission_time_per_round", 0.0)
        ),
        "avg_verification_time_per_round": float(
            aggregate.get("avg_verification_time_per_round", 0.0)
        ),
        "method_id": method,
        "sample_path": sample_path,
        "draft_model": model_name_from_path(draft_model_path),
        "target_model": model_name_from_path(target_model_path),
        "draft_model_path": draft_model_path,
        "target_model_path": target_model_path,
        "model_pair": (
            f"{model_name_from_path(draft_model_path)}+"
            f"{model_name_from_path(target_model_path)}"
        ),
        "num_draft_devices": num_draft_devices,
        "target_token_budget": target_token_budget,
        "condition_seed": condition_seed,
        "avg_round_latency": float(aggregate.get("avg_sim_time_per_round", 0.0)),
        "acceptance_rate": float(aggregate.get("avg_acceptance_rate", 0.0)),
        "accepted_per_round": total_accepted / max(1.0, total_rounds),
        "verification_rounds": int(aggregate.get("total_target_calls", total_rounds)),
        "budget_utilization": float(aggregate.get("budget_utilization", 0.0)),
        "total_drafted": int(aggregate.get("total_drafted_all", 0)),
        "wall_time": float(aggregate.get("wall_time", 0.0)),
    }
    if extra:
        record.update(extra)
    return record
