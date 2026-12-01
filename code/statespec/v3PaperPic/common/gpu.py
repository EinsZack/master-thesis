from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from typing import List


@dataclass(frozen=True)
class GPUStatus:
    index: int
    name: str
    memory_used_mb: int
    memory_free_mb: int
    memory_total_mb: int
    utilization_percent: int


def query_gpus() -> List[GPUStatus]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed:\n{proc.stdout}")

    statuses: List[GPUStatus] = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            continue
        statuses.append(
            GPUStatus(
                index=int(parts[0]),
                name=parts[1],
                memory_used_mb=int(parts[2]),
                memory_free_mb=int(parts[3]),
                memory_total_mb=int(parts[4]),
                utilization_percent=int(parts[5]),
            )
        )
    if not statuses:
        raise RuntimeError(f"No parseable GPU rows from nvidia-smi:\n{proc.stdout}")
    return statuses


def require_gpu(min_free_mb: int = 8_000) -> dict:
    statuses = query_gpus()
    best = max(
        statuses,
        key=lambda status: (
            status.memory_free_mb / max(1, status.memory_total_mb),
            status.memory_free_mb,
        ),
    )
    if best.memory_free_mb < min_free_mb:
        raise RuntimeError(
            f"Refusing model load: best GPU {best.index} has "
            f"{best.memory_free_mb} MiB free, below required {min_free_mb} MiB."
        )

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
        raise RuntimeError(
            "CUDA is unavailable to this Python process; refusing CPU fallback."
        )

    result = {
        "selected_by_preflight": asdict(best),
        "all_gpus": [asdict(status) for status in statuses],
        "torch_cuda_device_count": torch.cuda.device_count(),
        "torch_version": torch.__version__,
    }
    print("GPU_PREFLIGHT " + json.dumps(result, ensure_ascii=True), flush=True)
    return result


def assert_loaded_models_on_cuda(module) -> None:
    models = {
        "draft_model": getattr(module, "draft_model", None),
        "target_model": getattr(module, "target_model", None),
    }
    failures = []
    placements = {}
    for name, model in models.items():
        if model is None:
            failures.append(f"{name}=missing")
            continue
        try:
            parameter = next(model.parameters())
        except StopIteration:
            failures.append(f"{name}=no parameters")
            continue
        placements[name] = str(parameter.device)
        if not parameter.is_cuda:
            failures.append(f"{name}={parameter.device}")
    if failures:
        raise RuntimeError(
            "Model placement check failed; refusing CPU inference: "
            + ", ".join(failures)
        )
    print(
        "MODEL_PLACEMENT " + json.dumps(placements, ensure_ascii=True),
        flush=True,
    )
