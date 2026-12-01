import subprocess
import sys
from pathlib import Path


SAMPLE_JSON = "data/openai_humaneval/sample_164_4d.json"
OUTPUT_JSONL = "results/main_experiments/humaneval_main_results.jsonl"
LOG_DIR = Path("results/main_experiments/logs_humaneval")

MODEL_PAIRS = [
    ("./model/Qwen2.5-0.5B-Instruct", "./model/Qwen2.5-1.5B-Instruct"),
    ("./model/Qwen2.5-1.5B-Instruct", "./model/Qwen2.5-7B-Instruct"),
]

METHODS = [
    (
        "vanilla_sd",
        "edge_cloud_baseline_static_chain.py",
        ["--budget", "40"],
    ),
    (
        "dssd",
        "baselines/DSSD.py",
        ["--gamma", "10"],
    ),
    (
        "dsi",
        "baselines/DSI.py",
        ["--lookahead", "10", "--num_target_servers", "7"],
    ),
    (
        "goodspeed",
        "baselines/GOODSPEED.py",
        ["--budget", "40"],
    ),
    (
        "statespec",
        "edge_cloud_sim.py",
        ["--budget", "40", "--allocate_mode", "reward", "--threshold", "0.3"],
    ),
]


def model_name(path: str) -> str:
    return Path(path).name


def run_one(method: str, script: str, extra_args: list[str], draft: str, target: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{method}_{model_name(draft)}__{model_name(target)}.log"
    cmd = [
        sys.executable,
        script,
        "--sample_json",
        SAMPLE_JSON,
        "--dataset",
        "humaneval",
        "--draft_model_path",
        draft,
        "--target_model_path",
        target,
        "--max_new_tokens",
        "128",
        "--seed",
        "42",
        "--output_jsonl",
        OUTPUT_JSONL,
        *extra_args,
    ]
    print("=" * 100, flush=True)
    print(f"RUN {method}: {model_name(draft)} + {model_name(target)}", flush=True)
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
        print(f"FAILED {method}: see {log_path}", flush=True)
        raise SystemExit(proc.returncode)
    print(f"DONE {method}: {log_path}", flush=True)


def main() -> None:
    Path(OUTPUT_JSONL).parent.mkdir(parents=True, exist_ok=True)
    for draft, target in MODEL_PAIRS:
        for method, script, extra_args in METHODS:
            run_one(method, script, extra_args, draft, target)
    print(f"all done: {OUTPUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
