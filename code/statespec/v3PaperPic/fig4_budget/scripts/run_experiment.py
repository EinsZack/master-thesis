from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.experiment_driver import run_model_sweep, write_json


FIG_ROOT = V3_ROOT / "fig4_budget"
BUDGETS = [16, 24, 32, 40, 48, 64, 80]
SEEDS = [42, 142, 242]


def build_spec() -> Path:
    runs = []
    for seed in SEEDS:
        for budget in BUDGETS:
            runs.append(
                {
                    "run_id": f"statespec_budget{budget}_seed{seed}",
                    "method": "statespec",
                    "paper_method": "StateSpec",
                    "method_id": "statespec_v3_budget",
                    "dataset": "gsm8k",
                    "sample_json": "v3PaperPic/configs/samples/sweep_16_4d.json",
                    "num_devices": 4,
                    "budget": budget,
                    "max_new_tokens": 64,
                    "seed": seed,
                    "allocate_mode": "reward",
                    "threshold": 0.3,
                    "tree_width_mode": "fitted",
                    "v3_online_update": True,
                }
            )
    path = FIG_ROOT / "configs" / "budget_runs.json"
    write_json(
        path,
        {
            "experiment": "fig4_budget_sensitivity",
            "budgets": BUDGETS,
            "repeat_seeds": SEEDS,
            "runs": runs,
        },
    )
    return path


def main() -> None:
    run_model_sweep(
        method="statespec",
        spec_path=build_spec(),
        result_path=FIG_ROOT / "results" / "budget_raw.jsonl",
        trace_path=FIG_ROOT / "results" / "budget_rounds.jsonl",
        log_path=FIG_ROOT / "logs" / "budget.log",
    )
    print("Fig. 4 model-in-loop runs completed.")


if __name__ == "__main__":
    main()
