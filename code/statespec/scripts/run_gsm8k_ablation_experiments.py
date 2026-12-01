import subprocess
import sys
from pathlib import Path


SAMPLE_JSON = "data/gsm8k/sample_100_4d.json"
OUTPUT_JSONL = "results/ablation/gsm8k_0.5b_1.5b_ablation.jsonl"
LOG_DIR = Path("results/ablation/logs_gsm8k_0.5b_1.5b")

DRAFT_MODEL = "./model/Qwen2.5-0.5B-Instruct"
TARGET_MODEL = "./model/Qwen2.5-1.5B-Instruct"

RUNS = [
    (
        "statespec",
        "StateSpec",
        "edge_cloud_sim.py",
        [
            "--budget",
            "40",
            "--allocate_mode",
            "reward",
            "--threshold",
            "0.3",
            "--method_id",
            "statespec",
        ],
    ),
    (
        "statespec_equal_budget",
        "w/o Budget Scheduler",
        "edge_cloud_sim.py",
        [
            "--budget",
            "40",
            "--allocate_mode",
            "equal",
            "--threshold",
            "0.0",
            "--method_id",
            "statespec_equal_budget",
            "--tree_width_mode",
            "fill_budget",
        ],
    ),
    (
        "statespec_static_chain",
        "w/o Tree Constructor",
        "edge_cloud_baseline_static_chain.py",
        [
            "--budget",
            "40",
            "--allocation_mode",
            "cost",
            "--method_id",
            "statespec_static_chain",
        ],
    ),
    (
        "static_baseline",
        "w/o both",
        "edge_cloud_baseline_static_chain.py",
        [
            "--budget",
            "40",
            "--allocation_mode",
            "equal",
            "--method_id",
            "static_baseline",
        ],
    ),
]


def run_one(method_id: str, label: str, script: str, extra_args: list[str]) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{method_id}.log"
    cmd = [
        sys.executable,
        script,
        "--sample_json",
        SAMPLE_JSON,
        "--dataset",
        "gsm8k",
        "--draft_model_path",
        DRAFT_MODEL,
        "--target_model_path",
        TARGET_MODEL,
        "--max_new_tokens",
        "128",
        "--seed",
        "42",
        "--output_jsonl",
        OUTPUT_JSONL,
        *extra_args,
    ]
    print("=" * 100, flush=True)
    print(f"RUN {label} ({method_id})", flush=True)
    print(" ".join(cmd), flush=True)
    print(f"log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if proc.returncode != 0:
        print(f"FAILED {label}: see {log_path}", flush=True)
        raise SystemExit(proc.returncode)
    print(f"DONE {label}: {log_path}", flush=True)


def main() -> None:
    output_path = Path(OUTPUT_JSONL)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("", encoding="utf-8")
    for method_id, label, script, extra_args in RUNS:
        run_one(method_id, label, script, extra_args)
    print(f"all done: {OUTPUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
