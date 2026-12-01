import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLE_JSON = PROJECT_ROOT / "data/gsm8k/sample_100_4d.json"
OUT_DIR = PROJECT_ROOT / "experiments/tree_constructor_v2/results"
TMP_DIR = PROJECT_ROOT / "experiments/tree_constructor_v2/tmp"
LOG_DIR = PROJECT_ROOT / "experiments/tree_constructor_v2/logs"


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


def make_subset_sample(source: Path, samples_per_device: int) -> Path:
    with source.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if "meta" not in payload or "groups" not in payload:
        raise ValueError(f"Expected grouped sample JSON: {source}")

    groups = [
        list(group[:samples_per_device])
        for group in payload["groups"]
    ]
    group_size = min(len(group) for group in groups)
    groups = [group[:group_size] for group in groups]
    meta = dict(payload["meta"])
    meta["group_size"] = group_size
    meta["total"] = group_size * len(groups)
    meta["subset_from"] = str(source)
    meta["subset_samples_per_device"] = samples_per_device

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    subset_path = TMP_DIR / f"sample_{meta['total']}_{len(groups)}d.json"
    with subset_path.open("w", encoding="utf-8") as f:
        json.dump({"meta": meta, "groups": groups}, f, ensure_ascii=False, indent=2)
    return subset_path


def run_one(
    constructor: str,
    sample_json: Path,
    output_jsonl: Path,
    log_dir: Path,
    max_new_tokens: int,
    budget: int,
    seed: int,
    dataset: str,
    draft_model_path: str | None,
    target_model_path: str | None,
    verbose: bool,
    v3_policy_path: Path | None,
    v3_online_update: bool,
    v3_online_lr: float,
    v3_online_steps: int,
    v3_online_max_examples: int,
    v3_online_positive_weight: float,
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"statespec_tree_{constructor}.log"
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
        "--output_jsonl",
        str(output_jsonl),
    ]
    if draft_model_path is not None:
        cmd.extend(["--draft_model_path", draft_model_path])
    if target_model_path is not None:
        cmd.extend(["--target_model_path", target_model_path])
    if constructor == "v3" and v3_policy_path is not None:
        cmd.extend(["--v3_policy_path", str(v3_policy_path)])
    if constructor == "v3" and v3_online_update:
        cmd.extend(
            [
                "--v3_online_update",
                "--v3_online_lr",
                str(v3_online_lr),
                "--v3_online_steps",
                str(v3_online_steps),
                "--v3_online_max_examples",
                str(v3_online_max_examples),
                "--v3_online_positive_weight",
                str(v3_online_positive_weight),
            ]
        )
    if verbose:
        cmd.append("--verbose")

    print("=" * 100, flush=True)
    print(f"RUN tree_constructor={constructor}", flush=True)
    print(" ".join(cmd), flush=True)
    print(f"log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        env = dict(os.environ)
        env.pop("STATESPEC_ALLOW_CPU", None)
        proc = subprocess.run(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
    if proc.returncode != 0:
        print(f"FAILED tree_constructor={constructor}: see {log_path}", flush=True)
        raise SystemExit(proc.returncode)
    print(f"DONE tree_constructor={constructor}: {log_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="StateSpec tree constructor A/B runner")
    parser.add_argument("--sample_json", type=Path, default=DEFAULT_SAMPLE_JSON)
    parser.add_argument("--samples_per_device", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=str, default="gsm8k")
    parser.add_argument("--draft_model_path", type=str, default=None)
    parser.add_argument("--target_model_path", type=str, default=None)
    parser.add_argument("--full_sample", action="store_true", help="use sample_json as-is")
    parser.add_argument(
        "--constructors",
        nargs="+",
        default=["v1", "v2", "v3"],
        choices=["v1", "v2", "v3"],
        help="tree constructors to run",
    )
    parser.add_argument("--v3_policy_path", type=Path, default=None)
    parser.add_argument("--v3_online_update", action="store_true")
    parser.add_argument("--v3_online_lr", type=float, default=1e-3)
    parser.add_argument("--v3_online_steps", type=int, default=1)
    parser.add_argument("--v3_online_max_examples", type=int, default=256)
    parser.add_argument("--v3_online_positive_weight", type=float, default=2.0)
    parser.add_argument(
        "--append",
        action="store_true",
        help="append to the existing JSONL instead of replacing it",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    require_gpu()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_json = args.sample_json if args.full_sample else make_subset_sample(
        args.sample_json,
        args.samples_per_device,
    )
    output_jsonl = OUT_DIR / "tree_constructor_ab_results.jsonl"
    if output_jsonl.exists() and not args.append:
        output_jsonl.unlink()

    for constructor in args.constructors:
        run_one(
            constructor=constructor,
            sample_json=sample_json,
            output_jsonl=output_jsonl,
            log_dir=LOG_DIR,
            max_new_tokens=args.max_new_tokens,
            budget=args.budget,
            seed=args.seed,
            dataset=args.dataset,
            draft_model_path=args.draft_model_path,
            target_model_path=args.target_model_path,
            verbose=args.verbose,
            v3_policy_path=args.v3_policy_path,
            v3_online_update=args.v3_online_update,
            v3_online_lr=args.v3_online_lr,
            v3_online_steps=args.v3_online_steps,
            v3_online_max_examples=args.v3_online_max_examples,
            v3_online_positive_weight=args.v3_online_positive_weight,
        )

    print(json.dumps({"output_jsonl": str(output_jsonl), "sample_json": str(sample_json)}, indent=2))


if __name__ == "__main__":
    main()
