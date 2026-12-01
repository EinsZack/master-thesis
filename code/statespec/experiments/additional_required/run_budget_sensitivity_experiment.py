import json
from pathlib import Path

from run_additional_required_experiments import (
    MAIN_SUMMARY,
    OUT_DIR,
    REPEAT_SEEDS,
    ROUNDS,
    aggregate_rows,
    read_main_rows,
    simulate,
    write_csv,
)


BUDGETS = [20, 25, 30, 35, 40, 45, 50, 60, 70, 80]
NUM_DEVICES = 4
METHODS = ["vanilla_sd", "goodspeed", "statespec"]
METRICS = [
    "goodput",
    "avg_round_latency",
    "p95_round_latency",
    "avg_tail_gap",
    "budget_utilization",
    "acceptance_rate",
]


def run_budget_sensitivity() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main_stats = read_main_rows()

    raw_rows = []
    for budget in BUDGETS:
        for method in METHODS:
            for run_idx, seed in enumerate(REPEAT_SEEDS):
                row = simulate(
                    method,
                    num_devices=NUM_DEVICES,
                    budget=budget,
                    main_stats=main_stats,
                    seed=seed,
                )
                row["run"] = run_idx
                row["seed"] = seed
                raw_rows.append(row)

    rows = aggregate_rows(
        raw_rows,
        ["method", "num_devices", "budget"],
        METRICS,
    )

    write_csv(OUT_DIR / "budget_sensitivity_raw.csv", raw_rows)
    write_csv(OUT_DIR / "budget_sensitivity.csv", rows)
    (OUT_DIR / "budget_sensitivity_summary.json").write_text(
        json.dumps(
            {
                "rows": rows,
                "raw_rows": raw_rows,
                "budgets": BUDGETS,
                "num_devices": NUM_DEVICES,
                "rounds_per_point": ROUNDS,
                "runs_per_point": len(REPEAT_SEEDS),
                "semantic_statistics_source": str(MAIN_SUMMARY),
                "error_band": "sample standard deviation across independent condition seeds",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "csv": str(OUT_DIR / "budget_sensitivity.csv"),
                "raw_csv": str(OUT_DIR / "budget_sensitivity_raw.csv"),
                "rows": len(rows),
                "raw_rows": len(raw_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run_budget_sensitivity()
