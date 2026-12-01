from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.experiment_driver import run_model_sweep, write_json


FIG_ROOT = V3_ROOT / "fig3_ablation"
SAMPLE = "v3PaperPic/configs/samples/sweep_16_4d.json"
SEEDS = [42, 142, 242]


def common_run(seed: int) -> dict:
    return {
        "dataset": "gsm8k",
        "sample_json": SAMPLE,
        "num_devices": 4,
        "budget": 40,
        "max_new_tokens": 64,
        "seed": seed,
    }


def build_specs() -> tuple[Path, Path]:
    statespec_runs = []
    chain_runs = []
    for seed in SEEDS:
        statespec_runs.extend(
            [
                {
                    **common_run(seed),
                    "run_id": f"statespec_seed{seed}",
                    "method": "statespec",
                    "paper_method": "StateSpec",
                    "method_id": "statespec_v3",
                    "allocate_mode": "reward",
                    "threshold": 0.3,
                    "tree_width_mode": "fitted",
                    "v3_online_update": True,
                },
                {
                    **common_run(seed),
                    "run_id": f"equal_tree_seed{seed}",
                    "method": "statespec",
                    "paper_method": "w/o Budget Scheduler",
                    "method_id": "statespec_v3_equal_budget",
                    "allocate_mode": "equal",
                    "threshold": 0.0,
                    "tree_width_mode": "fill_budget",
                    "v3_online_update": True,
                },
            ]
        )
        chain_runs.extend(
            [
                {
                    **common_run(seed),
                    "run_id": f"cost_static_chain_seed{seed}",
                    "method": "static_chain",
                    "paper_method": "w/o Tree Constructor",
                    "method_id": "cost_static_chain",
                    "allocation_mode": "cost",
                },
                {
                    **common_run(seed),
                    "run_id": f"equal_static_chain_seed{seed}",
                    "method": "static_chain",
                    "paper_method": "w/o Both",
                    "method_id": "equal_static_chain",
                    "allocation_mode": "equal",
                },
            ]
        )

    statespec_spec = FIG_ROOT / "configs" / "statespec_runs.json"
    chain_spec = FIG_ROOT / "configs" / "chain_runs.json"
    write_json(
        statespec_spec,
        {
            "experiment": "fig3_ablation",
            "repeat_seeds": SEEDS,
            "runs": statespec_runs,
        },
    )
    write_json(
        chain_spec,
        {
            "experiment": "fig3_ablation",
            "repeat_seeds": SEEDS,
            "runs": chain_runs,
        },
    )
    return statespec_spec, chain_spec


def main() -> None:
    statespec_spec, chain_spec = build_specs()
    run_model_sweep(
        method="statespec",
        spec_path=statespec_spec,
        result_path=FIG_ROOT / "results" / "statespec_raw.jsonl",
        trace_path=FIG_ROOT / "results" / "statespec_rounds.jsonl",
        log_path=FIG_ROOT / "logs" / "statespec.log",
    )
    run_model_sweep(
        method="static_chain",
        spec_path=chain_spec,
        result_path=FIG_ROOT / "results" / "chain_raw.jsonl",
        trace_path=FIG_ROOT / "results" / "chain_rounds.jsonl",
        log_path=FIG_ROOT / "logs" / "chain.log",
    )
    print("Fig. 3 model-in-loop runs completed.")


if __name__ == "__main__":
    main()
