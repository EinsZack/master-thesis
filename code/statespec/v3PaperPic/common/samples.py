from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List


def load_grouped(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "groups" not in payload:
        raise ValueError(f"Expected grouped sample JSON: {path}")
    return payload


def flatten_groups(payload: Dict) -> List[Dict]:
    groups = payload.get("groups", [])
    max_size = max((len(group) for group in groups), default=0)
    flattened: List[Dict] = []
    for row_idx in range(max_size):
        for group in groups:
            if row_idx < len(group):
                flattened.append(group[row_idx])
    return flattened


def build_grouped_payload(
    samples: Iterable[Dict],
    *,
    num_devices: int,
    samples_per_device: int,
    source: Path,
    offset: int,
    tag: str,
) -> Dict:
    samples = list(samples)
    required = num_devices * samples_per_device
    selected = samples[offset : offset + required]
    if len(selected) != required:
        raise ValueError(
            f"{source} has only {len(samples)} flattened samples; "
            f"need {required} from offset {offset}."
        )
    groups = [[] for _ in range(num_devices)]
    for position, sample in enumerate(selected):
        groups[position % num_devices].append(sample)
    return {
        "meta": {
            "total": required,
            "num_groups": num_devices,
            "group_size": samples_per_device,
            "source": str(source),
            "offset": offset,
            "tag": tag,
        },
        "groups": groups,
    }


def write_grouped_sample(
    source: Path,
    output: Path,
    *,
    num_devices: int,
    samples_per_device: int,
    offset: int = 0,
    tag: str,
) -> None:
    payload = load_grouped(source)
    grouped = build_grouped_payload(
        flatten_groups(payload),
        num_devices=num_devices,
        samples_per_device=samples_per_device,
        source=source,
        offset=offset,
        tag=tag,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(grouped, handle, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {
                "output": str(output),
                "num_devices": num_devices,
                "samples_per_device": samples_per_device,
                "total": num_devices * samples_per_device,
                "offset": offset,
                "tag": tag,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic grouped samples")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num_devices", type=int, required=True)
    parser.add_argument("--samples_per_device", type=int, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--tag", type=str, required=True)
    args = parser.parse_args()
    write_grouped_sample(
        args.source,
        args.output,
        num_devices=args.num_devices,
        samples_per_device=args.samples_per_device,
        offset=args.offset,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
