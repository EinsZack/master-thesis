from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Dict, Iterable

from common.system_replay import MethodProfile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
MAIN_TABLE = V3_ROOT / "main_table" / "results" / "main_table_v3.json"
SMALL_PAIR = "Qwen2.5-0.5B-Instruct+Qwen2.5-1.5B-Instruct"


def load_main_profiles(path: Path = MAIN_TABLE) -> Dict[str, MethodProfile]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected = {
        row["method_id"]: row
        for row in payload["rows"]
        if row["dataset"] == "gsm8k" and row["model_pair"] == SMALL_PAIR
    }
    mapping = {
        "static_chain": "vanilla_sd",
        "goodspeed": "goodspeed",
        "dssd": "dssd",
        "statespec": "statespec_v3",
    }
    profiles = {}
    for replay_method, table_method in mapping.items():
        if table_method not in selected:
            raise RuntimeError(
                f"Missing {table_method} in canonical main table {path}"
            )
        row = selected[table_method]
        profiles[replay_method] = MethodProfile(
            method=replay_method,
            goodput=float(row["goodput_accepted"]),
            avg_round_latency=float(row["avg_round_latency"]),
            acceptance_rate=float(row["acceptance_rate"]),
            budget_utilization=float(row["budget_utilization"]),
            accepted_per_round=float(row["accepted_per_round"]),
            source=(
                f"{path.relative_to(PROJECT_ROOT)}:"
                f"{row['provenance']['source_file']}:"
                f"{row['provenance']['source_line']}"
            ),
        )
    return profiles


def mean_value(rows: Iterable[dict], key: str) -> float:
    return statistics.fmean(float(row[key]) for row in rows)


def add_equal_tree_profile(
    profiles: Dict[str, MethodProfile],
    path: Path | None = None,
) -> Dict[str, MethodProfile]:
    source = path or (
        V3_ROOT / "fig3_ablation" / "results" / "statespec_raw.jsonl"
    )
    source_rows = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    equal_rows = [
        row
        for row in source_rows
        if row["paper_method"] == "w/o Budget Scheduler"
    ]
    full_rows = [
        row
        for row in source_rows
        if row["paper_method"] == "StateSpec"
    ]
    if not equal_rows:
        raise RuntimeError(f"No equal-budget v3 tree rows in {source}")
    if not full_rows:
        raise RuntimeError(f"No full StateSpec rows in {source}")
    if "statespec" not in profiles:
        raise RuntimeError("StateSpec anchor profile is required")

    metric_names = [
        "goodput_accepted",
        "avg_round_latency",
        "acceptance_rate",
        "budget_utilization",
        "accepted_per_round",
    ]
    ratios = {
        metric: (
            mean_value(equal_rows, metric)
            / max(1e-12, mean_value(full_rows, metric))
        )
        for metric in metric_names
    }
    anchor = profiles["statespec"]
    result = dict(profiles)
    result["equal_tree"] = MethodProfile(
        method="equal_tree",
        goodput=anchor.goodput * ratios["goodput_accepted"],
        avg_round_latency=(
            anchor.avg_round_latency * ratios["avg_round_latency"]
        ),
        acceptance_rate=(
            anchor.acceptance_rate * ratios["acceptance_rate"]
        ),
        budget_utilization=min(
            1.0,
            anchor.budget_utilization * ratios["budget_utilization"],
        ),
        accepted_per_round=(
            anchor.accepted_per_round * ratios["accepted_per_round"]
        ),
        source=(
            "relative-transfer:"
            f"{source.relative_to(PROJECT_ROOT)}"
            f";anchor={anchor.source}"
            ";ratios="
            + ",".join(
                f"{metric}={ratios[metric]:.8f}"
                for metric in metric_names
            )
        ),
    )
    return result
