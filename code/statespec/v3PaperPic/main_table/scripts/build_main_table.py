from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
OUTPUT = V3_ROOT / "main_table" / "results" / "main_table_v3.json"

DATASETS = ["gsm8k", "humaneval"]
MODEL_PAIRS = [
    "Qwen2.5-0.5B-Instruct+Qwen2.5-1.5B-Instruct",
    "Qwen2.5-1.5B-Instruct+Qwen2.5-7B-Instruct",
]
METHODS = ["vanilla_sd", "dssd", "dsi", "goodspeed", "statespec_v3"]
PAPER_NAMES = {
    "vanilla_sd": "Vanilla SD",
    "dssd": "DSSD",
    "dsi": "DSI",
    "goodspeed": "GoodSpeed",
    "statespec_v3": "StateSpec",
}
BASELINE_FILES = [
    PROJECT_ROOT / "results" / "main_experiments" / "gsm8k_main_results.jsonl",
    PROJECT_ROOT / "results" / "main_experiments" / "humaneval_main_results.jsonl",
]
V3_FILES = [
    V3_ROOT / "main_table" / "results" / "statespec_small_raw.jsonl",
    V3_ROOT / "main_table" / "results" / "statespec_large_raw.jsonl",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(paths: Iterable[Path]) -> List[dict]:
    rows = []
    for path in paths:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_provenance"] = {
                "source_file": str(path.relative_to(PROJECT_ROOT)),
                "source_line": line_number,
                "source_sha256": sha256(path),
                "source_modified_at_utc": datetime.fromtimestamp(
                    path.stat().st_mtime,
                    tz=timezone.utc,
                ).isoformat(),
            }
            rows.append(row)
    return rows


def resource_metadata(method_id: str, row: dict) -> dict:
    return {
        "draft_devices": int(row.get("num_draft_devices", 4)),
        "target_servers": int(
            row.get("num_target_servers", 1)
        ),
        "target_server_tflops_each": float(row.get("edge_flops", 100.0)),
        "verification_mode": (
            "half-asynchronous multi-target"
            if method_id == "dsi"
            else "synchronous single-target"
        ),
    }


def compact_row(row: dict, method_id: str) -> dict:
    keys = [
        "dataset",
        "model_pair",
        "draft_model",
        "target_model",
        "draft_model_params",
        "target_model_params",
        "goodput_accepted",
        "total_sim_time",
        "total_accepted",
        "total_rounds",
        "avg_round_latency",
        "avg_draft_time_per_round",
        "avg_transmission_time_per_round",
        "avg_verification_time_per_round",
        "acceptance_rate",
        "accepted_per_round",
        "verification_rounds",
        "budget_utilization",
        "total_drafted",
        "target_token_budget",
        "condition_seed",
        "sample_path",
    ]
    result = {key: row.get(key) for key in keys}
    result.update(
        {
            "method_id": method_id,
            "paper_method": PAPER_NAMES[method_id],
            "resources": resource_metadata(method_id, row),
            "provenance": row["_provenance"],
        }
    )
    method_parameter_keys = {
        "vanilla_sd": ["allocation_mode"],
        "dssd": ["gamma", "edge_flops", "temperature", "top_k", "top_p"],
        "dsi": [
            "lookahead",
            "num_target_servers",
            "edge_flops",
            "timing_scope",
            "completed_target_calls",
            "canceled_jobs",
        ],
        "goodspeed": ["ema_alpha"],
        "statespec_v3": [
            "allocate_mode",
            "confidence_threshold",
            "d_min",
            "d_max",
            "latency_count_mode",
            "tree_width_mode",
            "tree_constructor",
            "v3_online_update",
            "v3_online_lr",
            "v3_online_steps",
            "v3_online_max_examples",
            "v3_online_positive_weight",
        ],
    }
    result["method_parameters"] = {
        key: row.get(key)
        for key in method_parameter_keys[method_id]
        if key in row
    }
    if method_id == "statespec_v3":
        result["tree_constructor"] = row.get("tree_constructor")
        result["v3_online_update"] = row.get("v3_online_update")
        result["v3_online_updates"] = row.get("v3_online_updates")
        result["v3_online_examples"] = row.get("v3_online_examples")
        result["v3_online_avg_loss"] = row.get("v3_online_avg_loss")
    return result


def validate_v3(row: dict) -> None:
    if row.get("tree_constructor") != "v3":
        raise RuntimeError(f"Non-v3 StateSpec row: {row.get('run_id')}")
    if row.get("v3_online_update") is not True:
        raise RuntimeError(f"Offline StateSpec row: {row.get('run_id')}")
    if int(row.get("v3_online_updates", 0)) <= 0:
        raise RuntimeError(f"No online updates: {row.get('run_id')}")


def main() -> None:
    baseline_rows = [
        row
        for row in read_rows(BASELINE_FILES)
        if row.get("method_id") in METHODS[:-1]
    ]
    v3_rows = read_rows(V3_FILES)
    for row in v3_rows:
        validate_v3(row)

    lookup: Dict[Tuple[str, str, str], dict] = {}
    for row in baseline_rows:
        lookup[
            (row["dataset"], row["model_pair"], row["method_id"])
        ] = row
    for row in v3_rows:
        lookup[
            (row["dataset"], row["model_pair"], "statespec_v3")
        ] = row

    rows = []
    for dataset in DATASETS:
        for model_pair in MODEL_PAIRS:
            for method_id in METHODS:
                key = (dataset, model_pair, method_id)
                if key not in lookup:
                    raise RuntimeError(f"Missing canonical table row: {key}")
                rows.append(compact_row(lookup[key], method_id))

    grouped: Dict[Tuple[str, str], List[dict]] = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["model_pair"]), []).append(row)
    for group in grouped.values():
        vanilla = next(row for row in group if row["method_id"] == "vanilla_sd")
        best_baseline_goodput = max(
            row["goodput_accepted"]
            for row in group
            if row["method_id"] != "statespec_v3"
        )
        for row in group:
            row["relative_goodput_vs_vanilla"] = (
                row["goodput_accepted"] / vanilla["goodput_accepted"]
            )
            row["latency_speedup_vs_vanilla"] = (
                vanilla["total_sim_time"] / row["total_sim_time"]
            )
            row["relative_goodput_vs_best_baseline"] = (
                row["goodput_accepted"] / best_baseline_goodput
            )

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Canonical StateSpec v3 main-table data source.",
        "row_order": {
            "datasets": DATASETS,
            "model_pairs": MODEL_PAIRS,
            "methods": METHODS,
        },
        "metric_definitions": {
            "goodput_accepted": "total accepted tokens / total simulated time",
            "relative_goodput_vs_vanilla": "method goodput / Vanilla SD goodput",
            "latency_speedup_vs_vanilla": "Vanilla SD total simulated time / method total simulated time",
            "acceptance_rate": "arithmetic mean of per-device task acceptance rates",
        },
        "rows": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
