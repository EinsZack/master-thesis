from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.experiment_driver import run_model_sweep, write_json


ROOT = V3_ROOT / "main_table"
MODEL_PAIRS = [
    (
        "small",
        "./model/Qwen2.5-0.5B-Instruct",
        "./model/Qwen2.5-1.5B-Instruct",
    ),
    (
        "large",
        "./model/Qwen2.5-1.5B-Instruct",
        "./model/Qwen2.5-7B-Instruct",
    ),
]


def build_spec(tag: str) -> Path:
    runs = [
        {
            "run_id": f"statespec_v3_gsm8k_{tag}_seed42",
            "method": "statespec",
            "paper_method": "StateSpec",
            "method_id": "statespec_v3",
            "dataset": "gsm8k",
            "sample_json": "data/gsm8k/sample_100_4d.json",
            "num_devices": 4,
            "budget": 40,
            "max_new_tokens": 128,
            "seed": 42,
            "allocate_mode": "reward",
            "threshold": 0.3,
            "tree_width_mode": "fitted",
            "v3_online_update": True,
        },
        {
            "run_id": f"statespec_v3_humaneval_{tag}_seed42",
            "method": "statespec",
            "paper_method": "StateSpec",
            "method_id": "statespec_v3",
            "dataset": "humaneval",
            "sample_json": "data/openai_humaneval/sample_164_4d.json",
            "num_devices": 4,
            "budget": 40,
            "max_new_tokens": 128,
            "seed": 42,
            "allocate_mode": "reward",
            "threshold": 0.3,
            "tree_width_mode": "fitted",
            "v3_online_update": True,
        },
    ]
    path = ROOT / "configs" / f"statespec_{tag}.json"
    write_json(
        path,
        {
            "experiment": "main_table_statespec_v3",
            "model_pair_tag": tag,
            "runs": runs,
        },
    )
    return path


def main() -> None:
    for tag, draft_model, target_model in MODEL_PAIRS:
        run_model_sweep(
            method="statespec",
            spec_path=build_spec(tag),
            result_path=ROOT / "results" / f"statespec_{tag}_raw.jsonl",
            trace_path=ROOT / "results" / f"statespec_{tag}_rounds.jsonl",
            log_path=ROOT / "logs" / f"statespec_{tag}.log",
            draft_model_path=draft_model,
            target_model_path=target_model,
            min_free_mb=8_000 if tag == "small" else 17_000,
        )
    print("All four canonical StateSpec v3 runs completed.")


if __name__ == "__main__":
    main()
