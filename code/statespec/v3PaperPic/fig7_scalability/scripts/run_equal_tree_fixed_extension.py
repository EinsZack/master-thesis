from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.profiles import add_equal_tree_profile, load_main_profiles
from common.result_io import write_json, write_jsonl
from common.system_replay import (
    Calibration,
    apply_calibration,
    simulate_raw,
)


ROOT = V3_ROOT / "fig7_scalability"
BASE_RAW = ROOT / "results" / "scalability_raw.jsonl"
PROPORTIONAL_EXTENSION = (
    ROOT / "results" / "equal_tree_scalability_raw.jsonl"
)
CALIBRATION_MANIFEST = (
    V3_ROOT / "fig6_straggler" / "results" / "straggler_manifest.json"
)
OUTPUT_RAW = (
    ROOT / "results" / "equal_tree_scalability_fixed_raw.jsonl"
)
OUTPUT_MANIFEST = (
    ROOT / "results" / "equal_tree_scalability_fixed_manifest.json"
)
DEVICE_COUNTS = [4, 6, 8, 10, 12, 14, 16, 18, 20]
SEEDS = [42, 142, 242, 342, 442]
ROUNDS = 1_200
FIXED_BUDGET = 40


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_equal_tree_calibration(profile) -> Calibration:
    manifest = json.loads(
        CALIBRATION_MANIFEST.read_text(encoding="utf-8")
    )
    calibration = Calibration(**manifest["calibrations"]["equal_tree"])
    if calibration.seeds != SEEDS:
        raise RuntimeError("Equal-Tree calibration uses different seeds")
    if not math.isclose(
        calibration.target_goodput,
        profile.goodput,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError("Equal-Tree calibration/profile mismatch")
    return calibration


def main() -> None:
    generated_at = datetime.now(timezone.utc).isoformat()
    protected_hashes_before = {
        str(BASE_RAW.relative_to(PROJECT_ROOT)): sha256_file(BASE_RAW),
        str(PROPORTIONAL_EXTENSION.relative_to(PROJECT_ROOT)): sha256_file(
            PROPORTIONAL_EXTENSION
        ),
    }
    profile = add_equal_tree_profile(load_main_profiles())["equal_tree"]
    calibration = load_equal_tree_calibration(profile)

    rows = []
    for seed in SEEDS:
        for num_devices in DEVICE_COUNTS:
            raw = simulate_raw(
                method="equal_tree",
                profile=profile,
                seed=seed,
                rounds=ROUNDS,
                num_devices=num_devices,
                budget=FIXED_BUDGET,
                seq_len_factor=calibration.seq_len_factor,
            )
            row = apply_calibration(raw, calibration)
            row["budget_regime"] = "fixed"
            row["profile_source"] = profile.source
            row["calibration_source"] = str(
                CALIBRATION_MANIFEST.relative_to(PROJECT_ROOT)
            )
            row["recorded_at_utc"] = generated_at
            rows.append(row)

    if len(rows) != len(SEEDS) * len(DEVICE_COUNTS):
        raise RuntimeError("Incomplete Equal-Tree fixed-budget sweep")
    if min(row["min_active_allocation"] for row in rows) < 1:
        raise RuntimeError("Equal-Tree violated the active-device floor")
    four_device_mean = sum(
        row["goodput"] for row in rows if row["num_devices"] == 4
    ) / len(SEEDS)
    if not math.isclose(
        four_device_mean,
        profile.goodput,
        rel_tol=1e-6,
        abs_tol=1e-9,
    ):
        raise RuntimeError("Equal-Tree canonical calibration did not recover")

    write_jsonl(OUTPUT_RAW, rows)
    protected_hashes_after = {
        path: sha256_file(PROJECT_ROOT / path)
        for path in protected_hashes_before
    }
    if protected_hashes_after != protected_hashes_before:
        raise RuntimeError("Existing scalability data changed")
    write_json(
        OUTPUT_MANIFEST,
        {
            "experiment": "fig7_equal_tree_fixed_scalability_extension",
            "generated_at_utc": generated_at,
            "mode": "model-calibrated system trace replay",
            "method": "equal_tree",
            "device_counts": DEVICE_COUNTS,
            "budget_regime": "fixed total verification budget of 40",
            "paired_seeds": SEEDS,
            "rounds_per_repeat": ROUNDS,
            "new_rows": len(rows),
            "protected_file_sha256": protected_hashes_after,
            "existing_rows_reused_without_rerun": 315,
            "profile": dataclasses.asdict(profile),
            "calibration": dataclasses.asdict(calibration),
            "calibration_source": str(
                CALIBRATION_MANIFEST.relative_to(PROJECT_ROOT)
            ),
            "notes": [
                "Only fixed-budget Equal-Budget Tree was newly replayed.",
                "The existing 270 core rows and 45 proportional Equal-Tree rows were not rerun.",
                "The fixed budget is an upper bound; realized drafted work remains subject to utilization and the one-node active-device floor.",
            ],
        },
    )
    print(OUTPUT_RAW)


if __name__ == "__main__":
    main()
