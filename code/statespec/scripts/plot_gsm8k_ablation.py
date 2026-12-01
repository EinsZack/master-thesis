import csv
import json
from pathlib import Path


INPUT_JSONL = Path("results/ablation/gsm8k_0.5b_1.5b_ablation.jsonl")
OUTPUT_CSV = Path("results/ablation/gsm8k_0.5b_1.5b_ablation_summary.csv")
OUTPUT_SVG = Path("results/ablation/gsm8k_0.5b_1.5b_ablation_bars.svg")
FONT_FAMILY = "Times New Roman, Times, serif"

ORDER = [
    ("statespec", "StateSpec"),
    ("statespec_equal_budget", "w/o Budget\nScheduler"),
    ("statespec_static_chain", "w/o Tree\nConstructor"),
    ("static_baseline", "w/o both"),
]

METRICS = [
    ("goodput_accepted", "Goodput", "tok/s"),
    ("avg_round_latency", "Round Latency", "s"),
    ("acceptance_rate", "Acceptance Rate", "%"),
]


def load_rows() -> list[dict]:
    rows = []
    for line in INPUT_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    by_id = {row["method_id"]: row for row in rows}
    return [by_id[method_id] for method_id, _ in ORDER]


def write_csv(rows: list[dict]) -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "method_id",
                "label",
                "goodput_accepted",
                "avg_round_latency",
                "acceptance_rate",
                "total_sim_time",
                "total_accepted",
                "total_rounds",
                "avg_draft_time_per_round",
                "avg_transmission_time_per_round",
                "avg_verification_time_per_round",
            ]
        )
        labels = dict(ORDER)
        for row in rows:
            writer.writerow(
                [
                    row["method_id"],
                    labels[row["method_id"]].replace("\n", " "),
                    row["goodput_accepted"],
                    row["avg_round_latency"],
                    row["acceptance_rate"],
                    row["total_sim_time"],
                    row["total_accepted"],
                    row["total_rounds"],
                    row["avg_draft_time_per_round"],
                    row["avg_transmission_time_per_round"],
                    row["avg_verification_time_per_round"],
                ]
            )


def text(x: float, y: float, content: str, size: int = 15, anchor: str = "middle") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT_FAMILY}" '
        f'font-size="{size}" text-anchor="{anchor}" fill="#1f2937">{content}</text>'
    )


def rect(x: float, y: float, w: float, h: float, fill: str) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" rx="2" />'


def render_svg(rows: list[dict]) -> None:
    width = 1240
    height = 500
    margin_left = 70
    top = 82
    chart_h = 260
    group_w = 270
    bar_w = 54
    gap = 18
    colors = ["#2563eb", "#16a34a", "#f59e0b"]
    labels = dict(ORDER)

    metric_max = {}
    for metric, _, _ in METRICS:
        metric_max[metric] = max(float(row[metric]) for row in rows) * 1.15

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff" />',
        text(width / 2, 38, "GSM8K Ablation: Qwen2.5-0.5B + Qwen2.5-1.5B", 24),
    ]

    legend_x = 350
    for idx, (_, name, unit) in enumerate(METRICS):
        x = legend_x + idx * 180
        parts.append(rect(x, 58, 18, 18, colors[idx]))
        parts.append(text(x + 28, 73, f"{name} ({unit})", 15, "start"))

    axis_y = top + chart_h
    parts.append(f'<line x1="{margin_left}" y1="{axis_y}" x2="{width - 45}" y2="{axis_y}" stroke="#9ca3af" stroke-width="1" />')

    for group_idx, row in enumerate(rows):
        group_x = margin_left + group_idx * group_w + 35
        for metric_idx, (metric, _, unit) in enumerate(METRICS):
            value = float(row[metric])
            display_value = value * 100.0 if metric == "acceptance_rate" else value
            scale_value = value
            h = chart_h * scale_value / metric_max[metric]
            x = group_x + metric_idx * (bar_w + gap)
            y = axis_y - h
            parts.append(rect(x, y, bar_w, h, colors[metric_idx]))
            parts.append(text(x + bar_w / 2, y - 8, f"{display_value:.2f}", 14))
        label_lines = labels[row["method_id"]].split("\n")
        for line_idx, line in enumerate(label_lines):
            parts.append(text(group_x + 92, axis_y + 32 + line_idx * 20, line, 15))

    parts.append(text(34, top + 120, "Normalized per metric", 14, "middle"))
    parts.append(
        f'<text x="34" y="220" font-family="{FONT_FAMILY}" font-size="14" '
        'text-anchor="middle" fill="#1f2937" transform="rotate(-90 34 210)">Bar height scaled within each metric</text>'
    )
    parts.append("</svg>")
    OUTPUT_SVG.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    rows = load_rows()
    write_csv(rows)
    render_svg(rows)
    print(OUTPUT_CSV)
    print(OUTPUT_SVG)


if __name__ == "__main__":
    main()
