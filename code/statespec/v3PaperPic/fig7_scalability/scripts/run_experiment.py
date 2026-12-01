from __future__ import annotations

import dataclasses
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.profiles import load_main_profiles
from common.result_io import write_json, write_jsonl
from common.system_replay import (
    apply_calibration,
    derive_calibrations,
    simulate_raw,
)


ROOT = V3_ROOT / "fig7_scalability"
METHODS = ["static_chain", "goodspeed", "statespec"]
DEVICE_COUNTS = [4, 6, 8, 10, 12, 14, 16, 18, 20]
REGIMES = ["fixed", "proportional"]
SEEDS = [42, 142, 242, 342, 442]
ROUNDS = 1_200


def main() -> None:
    generated_at = datetime.now(timezone.utc).isoformat()
    profiles = load_main_profiles()
    calibrations = derive_calibrations(
        profiles=profiles,
        methods=METHODS,
        seeds=SEEDS,
        rounds=ROUNDS,
    )

    rows = []
    for method in METHODS:
        for seed in SEEDS:
            for regime in REGIMES:
                for num_devices in DEVICE_COUNTS:
                    budget = (
                        40 if regime == "fixed" else 10 * num_devices
                    )
                    raw = simulate_raw(
                        method=method,
                        profile=profiles[method],
                        seed=seed,
                        rounds=ROUNDS,
                        num_devices=num_devices,
                        budget=budget,
                        seq_len_factor=calibrations[method].seq_len_factor,
                    )
                    row = apply_calibration(raw, calibrations[method])
                    row["budget_regime"] = regime
                    row["profile_source"] = profiles[method].source
                    row["recorded_at_utc"] = generated_at
                    rows.append(row)

    state_rows = [row for row in rows if row["method"] == "statespec"]
    if min(row["min_active_allocation"] for row in state_rows) < 1:
        raise RuntimeError("StateSpec violated the one-token active-device floor")

    write_jsonl(ROOT / "results" / "scalability_raw.jsonl", rows)
    write_json(
        ROOT / "results" / "scalability_manifest.json",
        {
            "experiment": "fig7_scalability",
            "generated_at_utc": generated_at,
            "mode": "model-calibrated system trace replay",
            "methods": METHODS,
            "device_counts": DEVICE_COUNTS,
            "budget_regimes": {
                "fixed": "total verification budget remains 40",
                "proportional": "verification budget is 10 per active device",
            },
            "paired_seeds": SEEDS,
            "rounds_per_repeat": ROUNDS,
            "calibrations": {
                method: dataclasses.asdict(value)
                for method, value in calibrations.items()
            },
        },
    )
    print(ROOT / "results" / "scalability_raw.jsonl")


if __name__ == "__main__":
    main()
