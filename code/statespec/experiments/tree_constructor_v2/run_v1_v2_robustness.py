import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "experiments/tree_constructor_v2/robustness"
RESULT_DIR = BASE_DIR / "results"
TMP_DIR = BASE_DIR / "tmp"
LOG_DIR = BASE_DIR / "logs"

DATASETS = {
    "gsm8k": PROJECT_ROOT / "data/gsm8k/sample_100_4d.json",
    "humaneval": PROJECT_ROOT / "data/openai_humaneval/sample_164_4d.json",
}


def require_gpu() -> None:
    smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if smi.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed:\n{smi.stdout}")

    torch_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch; "
                "assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'; "
                "print(torch.cuda.device_count())"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if torch_check.returncode != 0:
        raise RuntimeError(
            "CUDA is not available to this Python process; refusing CPU fallback.\n"
            f"nvidia-smi:\n{smi.stdout}\n"
            f"torch check:\n{torch_check.stdout}"
        )
    print("GPU preflight passed.", flush=True)
    print(smi.stdout.strip(), flush=True)
    print(f"torch cuda device_count={torch_check.stdout.strip()}", flush=True)


def load_samples(path: Path):
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict) and "groups" in payload:
        samples = []
        group_size = min(len(group) for group in payload["groups"])
        for i in range(group_size):
            for group in payload["groups"]:
                samples.append(group[i])
        meta = dict(payload.get("meta", {}))
        return samples, meta
    if isinstance(payload, dict) and "data" in payload:
        return payload["data"], dict(payload.get("meta", {}))
    if isinstance(payload, list):
        return payload, {}
    raise ValueError(f"Unsupported sample format: {path}")


def normalize_sample(item, idx: int, dataset: str):
    if "question" in item:
        return item
    if dataset == "humaneval":
        prompt = item.get("prompt")
        if prompt is None:
            raise ValueError("HumanEval sample missing prompt")
        return {
            "idx": item.get("task_id", idx),
            "question": prompt,
            "answer": item.get("canonical_solution", ""),
            "task_id": item.get("task_id", idx),
        }
    raise ValueError(f"Sample missing question field for dataset={dataset}")


def make_grouped_sample(dataset: str, num_devices: int, samples_per_device: int) -> Path:
    source = DATASETS[dataset]
    samples, meta = load_samples(source)
    needed = num_devices * samples_per_device
    if len(samples) < needed:
        raise ValueError(f"{source} has {len(samples)} samples, need {needed}")

    normalized = [
        normalize_sample(sample, idx, dataset)
        for idx, sample in enumerate(samples[:needed])
    ]
    groups = [[] for _ in range(num_devices)]
    for pos, sample in enumerate(normalized):
        groups[pos % num_devices].append(sample)

    out_meta = {
        "dataset": dataset,
        "source": str(source),
        "num_groups": num_devices,
        "group_size": samples_per_device,
        "total": needed,
        "subset": True,
        "source_meta": meta,
    }
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TMP_DIR / f"{dataset}_{needed}_{num_devices}d.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"meta": out_meta, "groups": groups}, f, ensure_ascii=False, indent=2)
    return out_path


def run_edge_cloud(
    *,
    experiment: str,
    dataset: str,
    sample_json: Path,
    constructor: str,
    num_devices: int,
    budget: int,
    max_new_tokens: int,
    seed: int,
    force: bool,
) -> dict:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    tag = f"{experiment}_{dataset}_{num_devices}d_b{budget}_{constructor}"
    jsonl_path = RESULT_DIR / f"{tag}.jsonl"
    log_path = LOG_DIR / f"{tag}.log"

    def read_existing() -> dict | None:
        if not jsonl_path.exists():
            return None
        with jsonl_path.open("r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        if len(records) != 1:
            return None
        row = records[0]
        if (
            Path(row.get("sample_path", "")) == sample_json
            and int(row.get("num_draft_devices", -1)) == num_devices
            and int(row.get("target_token_budget", -1)) == budget
            and int(row.get("condition_seed", -1)) == seed
            and row.get("tree_constructor") == constructor
        ):
            row.update(
                {
                    "experiment": experiment,
                    "constructor": constructor,
                    "dataset": dataset,
                    "num_devices": num_devices,
                    "budget": budget,
                    "budget_per_device": budget / max(1, num_devices),
                    "max_new_tokens": max_new_tokens,
                    "seed": seed,
                    "log_path": str(log_path),
                    "result_path": str(jsonl_path),
                }
            )
            return row
        return None

    existing = None if force else read_existing()
    if existing is not None:
        print(f"SKIP existing {tag}", flush=True)
        return existing
    if jsonl_path.exists():
        jsonl_path.unlink()

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "edge_cloud_sim.py"),
        "--sample_json",
        str(sample_json),
        "--dataset",
        dataset,
        "--budget",
        str(budget),
        "--allocate_mode",
        "reward",
        "--threshold",
        "0.3",
        "--max_new_tokens",
        str(max_new_tokens),
        "--seed",
        str(seed),
        "--tree_constructor",
        constructor,
        "--method_id",
        f"statespec_{constructor}",
        "--num_devices",
        str(num_devices),
        "--output_jsonl",
        str(jsonl_path),
    ]
    env = dict(os.environ)
    env.pop("STATESPEC_ALLOW_CPU", None)
    print(" ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed: {tag}; see {log_path}")

    with jsonl_path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if len(records) != 1:
        raise RuntimeError(f"Expected one record in {jsonl_path}, got {len(records)}")
    row = records[0]
    row.update(
        {
            "experiment": experiment,
            "constructor": constructor,
            "dataset": dataset,
            "num_devices": num_devices,
            "budget": budget,
            "budget_per_device": budget / max(1, num_devices),
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "log_path": str(log_path),
            "result_path": str(jsonl_path),
        }
    )
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = [
        "experiment",
        "constructor",
        "dataset",
        "num_devices",
        "budget",
        "budget_per_device",
        "goodput_accepted",
        "total_sim_time",
        "total_accepted",
        "total_rounds",
        "avg_round_latency",
        "acceptance_rate",
        "budget_utilization",
        "avg_draft_time_per_round",
        "avg_transmission_time_per_round",
        "avg_verification_time_per_round",
        "total_drafted",
        "draft_forward_per_drafted_token",
        "wall_time",
        "seed",
        "log_path",
        "result_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="StateSpec v1/v2 robustness experiments")
    parser.add_argument("--samples_per_device", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--force", action="store_true", help="rerun every point even if a matching JSONL exists")
    args = parser.parse_args()

    require_gpu()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    budgets = [24, 32, 40, 48, 56]
    device_counts = [2, 4, 6, 8]
    datasets = ["gsm8k", "humaneval"]
    if args.quick:
        budgets = [32, 40, 48]
        device_counts = [2, 4, 8]

    rows = []

    for budget in budgets:
        sample_json = make_grouped_sample("gsm8k", 4, args.samples_per_device)
        for constructor in ["v1", "v2"]:
            rows.append(
                run_edge_cloud(
                    experiment="budget",
                    dataset="gsm8k",
                    sample_json=sample_json,
                    constructor=constructor,
                    num_devices=4,
                    budget=budget,
                    max_new_tokens=args.max_new_tokens,
                    seed=args.seed,
                    force=args.force,
                )
            )

    for num_devices in device_counts:
        budget = 10 * num_devices
        sample_json = make_grouped_sample("gsm8k", num_devices, args.samples_per_device)
        for constructor in ["v1", "v2"]:
            rows.append(
                run_edge_cloud(
                    experiment="devices",
                    dataset="gsm8k",
                    sample_json=sample_json,
                    constructor=constructor,
                    num_devices=num_devices,
                    budget=budget,
                    max_new_tokens=args.max_new_tokens,
                    seed=args.seed,
                    force=args.force,
                )
            )

    for dataset in datasets:
        sample_json = make_grouped_sample(dataset, 4, args.samples_per_device)
        for constructor in ["v1", "v2"]:
            rows.append(
                run_edge_cloud(
                    experiment="dataset",
                    dataset=dataset,
                    sample_json=sample_json,
                    constructor=constructor,
                    num_devices=4,
                    budget=40,
                    max_new_tokens=args.max_new_tokens,
                    seed=args.seed,
                    force=args.force,
                )
            )

    csv_path = RESULT_DIR / "v1_v2_robustness.csv"
    json_path = RESULT_DIR / "v1_v2_robustness.json"
    write_csv(csv_path, rows)
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
