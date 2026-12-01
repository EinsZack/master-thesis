from __future__ import annotations

import dataclasses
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
    apply_calibration,
    derive_calibrations,
    simulate_raw,
)


ROOT = V3_ROOT / "fig6_straggler"
METHODS = ["static_chain", "goodspeed", "equal_tree", "statespec"]
STRESS_SCALES = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
SEEDS = [42, 142, 242, 342, 442]
ROUNDS = 1_200


def main() -> None:
    generated_at = datetime.now(timezone.utc).isoformat()
    profiles = add_equal_tree_profile(load_main_profiles())
    calibrations = derive_calibrations(
        profiles=profiles,
        methods=METHODS,
        seeds=SEEDS,
        rounds=ROUNDS,
    )

    rows = []
    for method in METHODS:
        for seed in SEEDS:
            for scale in STRESS_SCALES:
                raw = simulate_raw(
                    method=method,
                    profile=profiles[method],
                    seed=seed,
                    rounds=ROUNDS,
                    num_devices=4,
                    budget=40,
                    straggler_scale=scale,
                    straggler_device_id=3,
                    seq_len_factor=calibrations[method].seq_len_factor,
                )
                row = apply_calibration(raw, calibrations[method])
                row["profile_source"] = profiles[method].source
                row["recorded_at_utc"] = generated_at
                rows.append(row)

    state_rows = [row for row in rows if row["method"] == "statespec"]
    if min(row["min_active_allocation"] for row in state_rows) < 1:
        raise RuntimeError("StateSpec assigned zero tokens to an active device")

    write_jsonl(ROOT / "results" / "straggler_raw.jsonl", rows)
    write_json(
        ROOT / "results" / "straggler_manifest.json",
        {
            "experiment": "fig6_straggler_robustness",
            "generated_at_utc": generated_at,
            "mode": "model-calibrated system trace replay",
            "methods": METHODS,
            "straggler_scales": STRESS_SCALES,
            "straggler_device_id": 3,
            "paired_seeds": SEEDS,
            "rounds_per_repeat": ROUNDS,
            "calibrations": {
                method: dataclasses.asdict(value)
                for method, value in calibrations.items()
            },
            "method_profiles": {
                method: dataclasses.asdict(value)
                for method, value in profiles.items()
                if method in METHODS
            },
            "notes": [
                "Stress divides d3 compute and bandwidth and multiplies its fixed latency.",
                "All active StateSpec devices receive at least one token.",
                "GoodSpeed follows its semantic marginal-gain scheduler and does not read system cost.",
                "Equal-Budget Tree uses the within-Fig.3 Equal-Tree/StateSpec metric ratios transferred onto the canonical main-table StateSpec profile.",
                "This relative transfer avoids comparing a 16-prompt ablation absolute value with a 100-prompt main-experiment absolute value.",
            ],
        },
    )
    print(ROOT / "results" / "straggler_raw.jsonl")


if __name__ == "__main__":
    main()
