from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.experiment_driver import write_json


FIG_ROOT = V3_ROOT / "fig4_budget"
RERUN_ROOT = FIG_ROOT / "diagnostics" / "budget40_rerun"
SEEDS = [42, 142, 242]
RUN_IDS = {f"statespec_budget40_seed{seed}" for seed in SEEDS}
CORE_METRICS = [
    "goodput_accepted",
    "total_sim_time",
    "total_accepted",
    "total_rounds",
    "avg_round_latency",
    "acceptance_rate",
    "budget_utilization",
    "total_drafted",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    text = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    )
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace_runs(
    canonical: list[dict[str, Any]],
    replacements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    replacement_by_id = {row["run_id"]: row for row in replacements}
    if set(replacement_by_id) != RUN_IDS:
        raise RuntimeError("Rerun result IDs do not match canonical Budget 40 IDs")
    observed = {row["run_id"] for row in canonical if row["run_id"] in RUN_IDS}
    if observed != RUN_IDS:
        raise RuntimeError("Canonical Budget 40 run IDs are incomplete")
    return [
        replacement_by_id.get(row["run_id"], row) for row in canonical
    ]


def replace_rounds(
    canonical: list[dict[str, Any]],
    replacements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    replacement_by_id: dict[str, list[dict[str, Any]]] = {
        run_id: [] for run_id in RUN_IDS
    }
    for row in replacements:
        run_id = row["run_id"]
        if run_id not in replacement_by_id:
            raise RuntimeError(f"Unexpected rerun round ID: {run_id}")
        replacement_by_id[run_id].append(row)
    if any(not rows for rows in replacement_by_id.values()):
        raise RuntimeError("At least one Budget 40 rerun has no round traces")

    merged = []
    inserted = set()
    for row in canonical:
        run_id = row["run_id"]
        if run_id not in RUN_IDS:
            merged.append(row)
            continue
        if run_id not in inserted:
            merged.extend(replacement_by_id[run_id])
            inserted.add(run_id)
    if inserted != RUN_IDS:
        raise RuntimeError("Canonical round file is missing a Budget 40 run")
    return merged


def metric_comparison(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    old = {row["run_id"]: row for row in before}
    new = {row["run_id"]: row for row in after}
    rows = []
    for run_id in sorted(RUN_IDS):
        item = {
            "run_id": run_id,
            "seed": int(new[run_id]["condition_seed"]),
            "differences": {
                metric: float(new[run_id][metric])
                - float(old[run_id][metric])
                for metric in CORE_METRICS
            },
        }
        rows.append(item)
    return rows


def main() -> None:
    manifest_path = RERUN_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("canonical_applied"):
        raise RuntimeError("Budget 40 rerun has already been applied")

    canonical_raw_path = FIG_ROOT / "results" / "budget_raw.jsonl"
    canonical_round_path = FIG_ROOT / "results" / "budget_rounds.jsonl"
    expected_raw_hash = manifest["snapshot"]["canonical_raw_sha256"]
    expected_round_hash = manifest["snapshot"]["canonical_rounds_sha256"]
    if sha256(canonical_raw_path) != expected_raw_hash:
        raise RuntimeError("Canonical raw results changed after the snapshot")
    if sha256(canonical_round_path) != expected_round_hash:
        raise RuntimeError("Canonical round traces changed after the snapshot")

    canonical_raw = read_jsonl(canonical_raw_path)
    canonical_rounds = read_jsonl(canonical_round_path)
    rerun_raw = read_jsonl(
        RERUN_ROOT / "results" / "budget40_raw.jsonl"
    )
    rerun_rounds = read_jsonl(
        RERUN_ROOT / "results" / "budget40_rounds.jsonl"
    )
    old_budget40 = [
        row for row in canonical_raw if row["run_id"] in RUN_IDS
    ]
    comparisons = metric_comparison(old_budget40, rerun_raw)
    if any(
        difference != 0.0
        for row in comparisons
        for difference in row["differences"].values()
    ):
        print(
            "Core metrics changed in the full rerun; applying all runs "
            "according to the declared replacement policy.",
            flush=True,
        )

    merged_raw = replace_runs(canonical_raw, rerun_raw)
    merged_rounds = replace_rounds(canonical_rounds, rerun_rounds)
    if len(merged_raw) != len(canonical_raw):
        raise RuntimeError("Canonical run count changed during replacement")
    if len(merged_rounds) != len(canonical_rounds):
        raise RuntimeError("Canonical round count changed during replacement")

    atomic_write_jsonl(canonical_raw_path, merged_raw)
    atomic_write_jsonl(canonical_round_path, merged_rounds)

    canonical_core = FIG_ROOT / "results" / "raw_core"
    rerun_core = RERUN_ROOT / "results" / "raw_core"
    for run_id in RUN_IDS:
        shutil.copy2(
            rerun_core / f"{run_id}.jsonl",
            canonical_core / f"{run_id}.jsonl",
        )

    manifest["canonical_applied"] = True
    manifest["canonical_application"] = {
        "applied_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "all three validated reruns replaced together",
        "core_metric_comparison": comparisons,
        "canonical_raw_sha256_after": sha256(canonical_raw_path),
        "canonical_rounds_sha256_after": sha256(canonical_round_path),
        "canonical_run_count_after": len(merged_raw),
        "canonical_round_count_after": len(merged_rounds),
    }
    write_json(manifest_path, manifest)
    print(json.dumps(manifest["canonical_application"], indent=2))


if __name__ == "__main__":
    main()
