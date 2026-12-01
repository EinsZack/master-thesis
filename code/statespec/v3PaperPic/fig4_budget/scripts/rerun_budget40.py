from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.experiment_driver import run_model_sweep, write_json


FIG_ROOT = V3_ROOT / "fig4_budget"
RERUN_ROOT = FIG_ROOT / "diagnostics" / "budget40_rerun"
SEEDS = [42, 142, 242]
RUN_IDS = {f"statespec_budget40_seed{seed}" for seed in SEEDS}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    )
    path.write_text(text, encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_spec() -> Path:
    runs = [
        {
            "run_id": f"statespec_budget40_seed{seed}",
            "method": "statespec",
            "paper_method": "StateSpec",
            "method_id": "statespec_v3_budget",
            "dataset": "gsm8k",
            "sample_json": "v3PaperPic/configs/samples/sweep_16_4d.json",
            "num_devices": 4,
            "budget": 40,
            "max_new_tokens": 64,
            "seed": seed,
            "allocate_mode": "reward",
            "threshold": 0.3,
            "tree_width_mode": "fitted",
            "v3_online_update": True,
        }
        for seed in SEEDS
    ]
    path = RERUN_ROOT / "configs" / "budget40_runs.json"
    write_json(
        path,
        {
            "experiment": "fig4_budget40_isolated_rerun",
            "replacement_policy": (
                "Use all three rerun seeds or none; never select individual "
                "runs based on outcomes."
            ),
            "budget": 40,
            "repeat_seeds": SEEDS,
            "runs": runs,
        },
    )
    return path


def snapshot_existing() -> dict[str, Any]:
    canonical_raw = FIG_ROOT / "results" / "budget_raw.jsonl"
    canonical_rounds = FIG_ROOT / "results" / "budget_rounds.jsonl"
    old_raw = [
        row
        for row in read_jsonl(canonical_raw)
        if int(row["target_token_budget"]) == 40
    ]
    old_rounds = [
        row
        for row in read_jsonl(canonical_rounds)
        if row["run_id"] in RUN_IDS
    ]
    if len(old_raw) != len(SEEDS):
        raise RuntimeError(
            f"Expected {len(SEEDS)} old Budget 40 runs, found {len(old_raw)}"
        )

    snapshot_root = RERUN_ROOT / "snapshot"
    old_raw_path = snapshot_root / "budget40_raw_before_rerun.jsonl"
    old_rounds_path = snapshot_root / "budget40_rounds_before_rerun.jsonl"
    write_jsonl(old_raw_path, old_raw)
    write_jsonl(old_rounds_path, old_rounds)

    copied_core = []
    core_root = FIG_ROOT / "results" / "raw_core"
    for run_id in sorted(RUN_IDS):
        source = core_root / f"{run_id}.jsonl"
        destination = snapshot_root / "raw_core" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied_core.append(str(destination.relative_to(V3_ROOT)))

    return {
        "canonical_raw_sha256": sha256(canonical_raw),
        "canonical_rounds_sha256": sha256(canonical_rounds),
        "old_run_count": len(old_raw),
        "old_round_count": len(old_rounds),
        "old_raw_snapshot": str(old_raw_path.relative_to(V3_ROOT)),
        "old_round_snapshot": str(old_rounds_path.relative_to(V3_ROOT)),
        "old_core_snapshots": copied_core,
    }


def validate_rerun(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if len(rows) != len(SEEDS):
        raise RuntimeError(
            f"Expected {len(SEEDS)} rerun records, found {len(rows)}"
        )
    observed = {
        (
            int(row["target_token_budget"]),
            int(row["condition_seed"]),
            row["run_id"],
        )
        for row in rows
    }
    expected = {
        (40, seed, f"statespec_budget40_seed{seed}") for seed in SEEDS
    }
    if observed != expected:
        raise RuntimeError(
            f"Rerun identity mismatch: observed={observed}, expected={expected}"
        )
    for row in rows:
        placements = row.get("gpu_preflight", {})
        if int(placements.get("torch_cuda_device_count", 0)) <= 0:
            raise RuntimeError(f"Missing CUDA preflight in {row['run_id']}")
    return rows


def main() -> None:
    result_path = RERUN_ROOT / "results" / "budget40_raw.jsonl"
    trace_path = RERUN_ROOT / "results" / "budget40_rounds.jsonl"
    if result_path.exists() or trace_path.exists():
        raise RuntimeError(
            f"Refusing to overwrite an existing rerun under {RERUN_ROOT}"
        )

    snapshot = snapshot_existing()
    spec_path = build_spec()
    run_model_sweep(
        method="statespec",
        spec_path=spec_path,
        result_path=result_path,
        trace_path=trace_path,
        log_path=RERUN_ROOT / "logs" / "budget40_rerun.log",
        overwrite=True,
    )
    rows = validate_rerun(result_path)
    manifest = {
        "experiment": "fig4_budget40_isolated_rerun",
        "reason": (
            "Re-evaluate the unusually low and variable canonical Budget 40 "
            "point using the exact original three-seed protocol."
        ),
        "replacement_policy": (
            "If the rerun passes validation, replace all three canonical "
            "Budget 40 runs together regardless of their measured outcomes."
        ),
        "snapshot": snapshot,
        "rerun": {
            "spec": str(spec_path.relative_to(V3_ROOT)),
            "result": str(result_path.relative_to(V3_ROOT)),
            "trace": str(trace_path.relative_to(V3_ROOT)),
            "result_sha256": sha256(result_path),
            "trace_sha256": sha256(trace_path),
            "runs": [
                {
                    "seed": int(row["condition_seed"]),
                    "goodput": float(row["goodput_accepted"]),
                    "avg_round_latency": float(row["avg_round_latency"]),
                    "acceptance_rate": float(row["acceptance_rate"]),
                    "rounds": int(row["total_rounds"]),
                    "gpu": row["gpu_preflight"]["selected_by_preflight"],
                }
                for row in rows
            ],
        },
        "canonical_applied": False,
    }
    write_json(RERUN_ROOT / "manifest.json", manifest)
    print(json.dumps(manifest["rerun"], indent=2))


if __name__ == "__main__":
    main()
