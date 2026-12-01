from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Iterable, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"


EXPECTED_FIGURES = [
    V3_ROOT / "fig3_ablation" / "figures" / "fig3_ablation.pdf",
    V3_ROOT / "fig4_budget" / "figures" / "fig4_budget_tradeoff.pdf",
    V3_ROOT / "fig5_network" / "figures" / "fig5_network_combined.pdf",
    V3_ROOT / "fig5_network" / "figures" / "fig5_network_goodput.pdf",
    V3_ROOT / "fig5_network" / "figures" / "fig5_network_round_latency.pdf",
    V3_ROOT / "fig6_straggler" / "figures" / "fig6_straggler_combined.pdf",
    V3_ROOT / "fig6_straggler" / "figures" / "fig6_straggler_goodput.pdf",
    V3_ROOT / "fig6_straggler" / "figures" / "fig6_straggler_tail_gap.pdf",
    V3_ROOT / "fig7_scalability" / "figures" / "fig7_scalability.pdf",
    V3_ROOT
    / "fig7_scalability"
    / "figures"
    / "fig7_scalability_absolute_goodput_preview.pdf",
    V3_ROOT
    / "fig7_scalability"
    / "figures"
    / "fig7_scalability_proportional_fixed_preview.pdf",
    V3_ROOT
    / "fig7_scalability"
    / "figures"
    / "fig7_scalability_heatmap_only_preview.pdf",
    V3_ROOT / "scorer_calibration" / "figures" / "scorer_calibration.pdf",
]


def read_jsonl(path: Path) -> List[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def png_size(path: Path) -> tuple[int, int]:
    payload = path.read_bytes()[:24]
    if payload[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG: {path}")
    return struct.unpack(">II", payload[16:24])


def assert_times_font(path: Path) -> None:
    payload = path.read_bytes()
    if b"TimesNewRoman" not in payload:
        raise AssertionError(f"Times New Roman is not embedded in {path}")


def require_paths(paths: Iterable[Path], allow_pending: bool) -> List[Path]:
    missing = [path for path in paths if not path.exists()]
    if missing and not allow_pending:
        raise FileNotFoundError(
            "Missing required artifacts:\n"
            + "\n".join(str(path) for path in missing)
        )
    return missing


def validate_main_table() -> None:
    path = V3_ROOT / "main_table" / "results" / "main_table_v3.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["rows"]
    assert len(rows) == 20, len(rows)
    state_rows = [
        row for row in rows if row["method_id"] == "statespec_v3"
    ]
    assert len(state_rows) == 4
    for row in state_rows:
        assert row["tree_constructor"] == "v3"
        assert row["v3_online_update"] is True
        assert row["v3_online_updates"] > 0
    dsi_rows = [row for row in rows if row["method_id"] == "dsi"]
    assert all(row["resources"]["target_servers"] == 7 for row in dsi_rows)


def validate_ablation() -> None:
    path = V3_ROOT / "fig3_ablation" / "results" / "ablation_summary.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 4
    assert all(row["repeats"] == 3 for row in rows)
    raw = read_jsonl(
        V3_ROOT / "fig3_ablation" / "results" / "statespec_raw.jsonl"
    ) + read_jsonl(
        V3_ROOT / "fig3_ablation" / "results" / "chain_raw.jsonl"
    )
    assert len(raw) == 12
    assert {row["paired_trace_seed"] for row in raw} == {42, 142, 242}


def validate_budget() -> None:
    path = V3_ROOT / "fig4_budget" / "results" / "budget_summary.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    assert [row["budget"] for row in rows] == [16, 24, 32, 40, 48, 64, 80]
    assert all(row["repeats"] == 3 for row in rows)
    raw = read_jsonl(
        V3_ROOT / "fig4_budget" / "results" / "budget_raw.jsonl"
    )
    assert len(raw) == 21
    assert {row["paired_trace_seed"] for row in raw} == {42, 142, 242}


def validate_network() -> None:
    path = V3_ROOT / "fig5_network" / "results" / "network_summary.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 4 * 11
    assert all(row["repeats"] == 5 for row in rows)
    raw = read_jsonl(
        V3_ROOT / "fig5_network" / "results" / "network_raw.jsonl"
    )
    assert len(raw) == 4 * 11 * 5
    assert {row["seed"] for row in raw} == {42, 142, 242, 342, 442}


def validate_straggler() -> None:
    summary_path = (
        V3_ROOT / "fig6_straggler" / "results" / "straggler_summary.json"
    )
    rows = json.loads(summary_path.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 4 * 11
    assert all(row["repeats"] == 5 for row in rows)
    raw = read_jsonl(
        V3_ROOT / "fig6_straggler" / "results" / "straggler_raw.jsonl"
    )
    state_rows = [row for row in raw if row["method"] == "statespec"]
    assert len(raw) == 4 * 11 * 5
    assert min(row["min_active_allocation"] for row in state_rows) >= 1
    manifest = json.loads(
        (
            V3_ROOT
            / "fig6_straggler"
            / "results"
            / "straggler_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["method_profiles"]["equal_tree"]["source"].startswith(
        "relative-transfer:"
    )


def validate_scalability() -> None:
    path = (
        V3_ROOT / "fig7_scalability" / "results" / "scalability_summary.json"
    )
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 3 * 2 * 9
    assert all(row["repeats"] == 5 for row in rows)
    raw = read_jsonl(
        V3_ROOT
        / "fig7_scalability"
        / "results"
        / "scalability_raw.jsonl"
    )
    assert len(raw) == 3 * 2 * 9 * 5
    state_rows = [row for row in raw if row["method"] == "statespec"]
    assert min(row["min_active_allocation"] for row in state_rows) >= 1


def validate_scalability_extension() -> None:
    root = V3_ROOT / "fig7_scalability"
    extension = read_jsonl(
        root / "results" / "equal_tree_scalability_raw.jsonl"
    )
    assert len(extension) == 9 * 5
    assert {row["method"] for row in extension} == {"equal_tree"}
    assert {row["seed"] for row in extension} == {42, 142, 242, 342, 442}
    assert {row["num_devices"] for row in extension} == set(
        range(4, 21, 2)
    )
    assert all(row["budget"] == 10 * row["num_devices"] for row in extension)
    assert min(row["min_active_allocation"] for row in extension) >= 1

    manifest = json.loads(
        (
            root
            / "results"
            / "equal_tree_scalability_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["new_rows"] == 45
    assert manifest["existing_rows_reused_without_rerun"] == 270
    assert manifest["profile"]["source"].startswith("relative-transfer:")
    assert manifest["existing_scalability_raw_sha256"] == sha256_file(
        root / "results" / "scalability_raw.jsonl"
    )

    summary = json.loads(
        (
            root
            / "results"
            / "scalability_absolute_goodput_preview_summary.json"
        ).read_text(encoding="utf-8")
    )["rows"]
    assert len(summary) == 45
    equal_rows = [row for row in summary if row["method"] == "equal_tree"]
    assert len(equal_rows) == 9
    assert all(row["repeats"] == 5 for row in equal_rows)


def validate_scalability_fixed_extension() -> None:
    root = V3_ROOT / "fig7_scalability"
    extension = read_jsonl(
        root / "results" / "equal_tree_scalability_fixed_raw.jsonl"
    )
    assert len(extension) == 9 * 5
    assert {row["method"] for row in extension} == {"equal_tree"}
    assert {row["seed"] for row in extension} == {42, 142, 242, 342, 442}
    assert {row["num_devices"] for row in extension} == set(
        range(4, 21, 2)
    )
    assert all(row["budget"] == 40 for row in extension)
    assert all(row["budget_regime"] == "fixed" for row in extension)
    assert min(row["min_active_allocation"] for row in extension) >= 1

    manifest = json.loads(
        (
            root
            / "results"
            / "equal_tree_scalability_fixed_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["new_rows"] == 45
    assert manifest["existing_rows_reused_without_rerun"] == 315
    assert manifest["profile"]["source"].startswith("relative-transfer:")
    for relative_path, expected_hash in manifest[
        "protected_file_sha256"
    ].items():
        assert sha256_file(PROJECT_ROOT / relative_path) == expected_hash

    summary = json.loads(
        (
            root
            / "results"
            / "fig7_scalability_proportional_fixed_preview_summary.json"
        ).read_text(encoding="utf-8")
    )["rows"]
    assert len(summary) == 45
    fixed_rows = [
        row for row in summary if row["budget_regime"] == "fixed"
    ]
    proportional_rows = [
        row for row in summary if row["budget_regime"] == "proportional"
    ]
    assert len(fixed_rows) == 4 * 9
    assert len(proportional_rows) == 9
    assert {row["method"] for row in proportional_rows} == {"statespec"}
    assert all(row["repeats"] == 5 for row in summary)


def validate_scalability_heatmap_only() -> None:
    path = (
        V3_ROOT
        / "fig7_scalability"
        / "results"
        / "fig7_scalability_heatmap_only_preview_summary.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["budget_regime"] == (
        "10 verification slots per active device"
    )
    rows = payload["rows"]
    assert len(rows) == 4 * 9
    assert {row["method"] for row in rows} == {
        "static_chain",
        "goodspeed",
        "equal_tree",
        "statespec",
    }
    assert {row["budget_regime"] for row in rows} == {"proportional"}
    assert all(row["budget"] == 10 * row["num_devices"] for row in rows)
    assert all(row["repeats"] == 5 for row in rows)


def validate_calibration() -> None:
    manifest = json.loads(
        (
            V3_ROOT
            / "scorer_calibration"
            / "results"
            / "calibration_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["frozen_evaluation"] is True
    assert manifest["checkpoint_hash"] == manifest["evaluation_hash"]
    assert manifest["heldout_nodes"] > 100
    assert 0 < manifest["heldout_positive_nodes"] < manifest["heldout_nodes"]
    assert manifest["online_positive_weight"] == 2.0
    predictions = read_jsonl(
        V3_ROOT
        / "scorer_calibration"
        / "results"
        / "heldout_predictions.jsonl"
    )
    assert len(predictions) == manifest["heldout_nodes"]
    assert sum(row["label"] for row in predictions) == (
        manifest["heldout_positive_nodes"]
    )
    eval_result = read_jsonl(
        V3_ROOT / "scorer_calibration" / "results" / "eval_result.jsonl"
    )
    assert len(eval_result) == 1
    assert eval_result[0]["v3_online_updates"] == 0
    assert eval_result[0]["v3_online_examples"] == 0
    summary = json.loads(
        (
            V3_ROOT
            / "scorer_calibration"
            / "results"
            / "calibration_summary.json"
        ).read_text(encoding="utf-8")
    )
    assert 0.0 <= summary["metrics"]["auroc"] <= 1.0
    assert summary["probability_definition"]["positive_weight"] == 2.0


def validate_paired_png_sizes() -> None:
    pairs = [
        (
            V3_ROOT / "fig5_network" / "figures" / "fig5_network_goodput.png",
            V3_ROOT
            / "fig5_network"
            / "figures"
            / "fig5_network_round_latency.png",
        ),
        (
            V3_ROOT
            / "fig6_straggler"
            / "figures"
            / "fig6_straggler_goodput.png",
            V3_ROOT
            / "fig6_straggler"
            / "figures"
            / "fig6_straggler_tail_gap.png",
        ),
    ]
    for first, second in pairs:
        first_size = png_size(first)
        second_size = png_size(second)
        if first_size != second_size:
            raise AssertionError(
                f"Paired PNG dimensions differ: {first_size} vs "
                f"{second_size}: {first}, {second}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-pending", action="store_true")
    args = parser.parse_args()

    data_checks = [
        (
            V3_ROOT / "main_table" / "results" / "main_table_v3.json",
            validate_main_table,
        ),
        (
            V3_ROOT
            / "fig3_ablation"
            / "results"
            / "ablation_summary.json",
            validate_ablation,
        ),
        (
            V3_ROOT / "fig4_budget" / "results" / "budget_summary.json",
            validate_budget,
        ),
        (
            V3_ROOT / "fig5_network" / "results" / "network_summary.json",
            validate_network,
        ),
        (
            V3_ROOT
            / "fig6_straggler"
            / "results"
            / "straggler_summary.json",
            validate_straggler,
        ),
        (
            V3_ROOT
            / "fig7_scalability"
            / "results"
            / "scalability_summary.json",
            validate_scalability,
        ),
        (
            V3_ROOT
            / "fig7_scalability"
            / "results"
            / "scalability_absolute_goodput_preview_summary.json",
            validate_scalability_extension,
        ),
        (
            V3_ROOT
            / "fig7_scalability"
            / "results"
            / "fig7_scalability_proportional_fixed_preview_summary.json",
            validate_scalability_fixed_extension,
        ),
        (
            V3_ROOT
            / "fig7_scalability"
            / "results"
            / "fig7_scalability_heatmap_only_preview_summary.json",
            validate_scalability_heatmap_only,
        ),
        (
            V3_ROOT
            / "scorer_calibration"
            / "results"
            / "calibration_summary.json",
            validate_calibration,
        ),
    ]
    missing_data = require_paths(
        [path for path, _ in data_checks], args.allow_pending
    )
    for path, check in data_checks:
        if path.exists():
            check()

    missing_figures = require_paths(EXPECTED_FIGURES, args.allow_pending)
    for path in EXPECTED_FIGURES:
        if path.exists():
            assert_times_font(path)

    if not missing_figures:
        validate_paired_png_sizes()

    print(
        json.dumps(
            {
                "status": (
                    "PASS"
                    if not missing_data and not missing_figures
                    else "PENDING"
                ),
                "missing_data": [str(path) for path in missing_data],
                "missing_figures": [str(path) for path in missing_figures],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
