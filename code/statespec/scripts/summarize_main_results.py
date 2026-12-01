import csv
import json
import sys
from pathlib import Path


def main() -> None:
    result_dir = Path("results/main_experiments")
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else result_dir / "gsm8k_main_results.jsonl"
    output_stem = input_path.with_suffix("")
    rows = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    fields = [
        "dataset",
        "model_pair",
        "method",
        "goodput_accepted",
        "total_sim_time",
        "total_accepted",
        "total_rounds",
        "avg_draft_time_per_round",
        "avg_transmission_time_per_round",
        "avg_verification_time_per_round",
        "avg_round_latency",
        "acceptance_rate",
        "accepted_per_round",
        "verification_rounds",
        "budget_utilization",
        "total_drafted",
        "wall_time",
    ]

    csv_path = output_stem.with_name(output_stem.name + "_summary.csv")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})

    md_path = output_stem.with_name(output_stem.name + "_summary.md")
    with md_path.open("w", encoding="utf-8") as f:
        f.write(
            "| Dataset | Model Pair | Method | Goodput | Total Sim Time | "
            "Total Accepted | Total Rounds | Avg Draft | Avg Trans. | Avg Verify | "
            "Avg Round Latency | Acceptance | Accepted/Round | Verif. Rounds | "
            "Budget Util. |\n"
        )
        f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                f"| {row['dataset']} | {row['model_pair']} | {row['method']} | "
                f"{row['goodput_accepted']:.4f} | "
                f"{row['total_sim_time']:.4f} | "
                f"{row['total_accepted']} | "
                f"{row['total_rounds']} | "
                f"{row.get('avg_draft_time_per_round', 0.0):.4f} | "
                f"{row.get('avg_transmission_time_per_round', 0.0):.4f} | "
                f"{row.get('avg_verification_time_per_round', 0.0):.4f} | "
                f"{row['avg_round_latency']:.4f} | "
                f"{row['acceptance_rate']:.4f} | "
                f"{row['accepted_per_round']:.4f} | "
                f"{row['verification_rounds']} | "
                f"{row['budget_utilization']:.4f} |\n"
            )

    print(f"rows={len(rows)}")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
