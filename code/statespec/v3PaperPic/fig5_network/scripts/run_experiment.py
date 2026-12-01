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


ROOT = V3_ROOT / "fig5_network"
METHODS = ["static_chain", "goodspeed", "dssd", "statespec"]
LATENCY_SCALES = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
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
            for scale in LATENCY_SCALES:
                raw = simulate_raw(
                    method=method,
                    profile=profiles[method],
                    seed=seed,
                    rounds=ROUNDS,
                    num_devices=4,
                    budget=40,
                    network_latency_scale=scale,
                    seq_len_factor=calibrations[method].seq_len_factor,
                )
                row = apply_calibration(raw, calibrations[method])
                row["profile_source"] = profiles[method].source
                row["recorded_at_utc"] = generated_at
                rows.append(row)

    write_jsonl(ROOT / "results" / "network_raw.jsonl", rows)
    write_json(
        ROOT / "results" / "network_manifest.json",
        {
            "experiment": "fig5_network_robustness",
            "generated_at_utc": generated_at,
            "mode": "model-calibrated system trace replay",
            "methods": METHODS,
            "network_latency_scales": LATENCY_SCALES,
            "paired_seeds": SEEDS,
            "rounds_per_repeat": ROUNDS,
            "calibrations": {
                method: dataclasses.asdict(value)
                for method, value in calibrations.items()
            },
            "notes": [
                "Only device fixed latency_ms is scaled.",
                "Compute and bandwidth drop/burst traces are paired by seed.",
                "DSSD uses one strongest draft device and gamma=10.",
                "GoodSpeed scheduling does not consume system latency.",
                "StateSpec guarantees at least one token per active device.",
            ],
        },
    )
    print(ROOT / "results" / "network_raw.jsonl")


if __name__ == "__main__":
    main()
