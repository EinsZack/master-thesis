from __future__ import annotations

import json

from plot_violin_line_preview import plot, read_data


OUTPUT_STEM = "scorer_calibration_count_scaled_violin_line_preview"


def main() -> None:
    scores, labels, bins, auroc = read_data()
    plot(
        scores,
        labels,
        bins,
        auroc,
        scale_width_by_count=True,
        output_stem=OUTPUT_STEM,
    )
    print(
        json.dumps(
            {
                "status": "generated",
                "heldout_nodes": len(scores),
                "rejected_nodes": int((labels == 0).sum()),
                "accepted_nodes": int((labels == 1).sum()),
                "width_ratio_accepted_to_rejected": float(
                    (labels == 1).sum() / (labels == 0).sum()
                ),
                "output_stem": OUTPUT_STEM,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
