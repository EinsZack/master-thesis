from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
PYTHON = Path("/root/miniforge3/envs/sd/bin/python")
MODEL_RUNNER = V3_ROOT / "common" / "model_in_loop_runner.py"


def require_under_v3(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(V3_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Path must stay under {V3_ROOT}: {resolved}") from exc
    return resolved


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = require_under_v3(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_model_sweep(
    *,
    method: str,
    spec_path: Path,
    result_path: Path,
    trace_path: Path,
    log_path: Path,
    draft_model_path: str = "./model/Qwen2.5-0.5B-Instruct",
    target_model_path: str = "./model/Qwen2.5-1.5B-Instruct",
    overwrite: bool = True,
    min_free_mb: int = 8_000,
) -> None:
    for path in (spec_path, result_path, trace_path, log_path):
        require_under_v3(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(PYTHON),
        "-u",
        str(MODEL_RUNNER),
        "--method",
        method,
        "--spec",
        str(spec_path),
        "--results",
        str(result_path),
        "--traces",
        str(trace_path),
        "--min_free_mb",
        str(min_free_mb),
        "--draft_model_path",
        draft_model_path,
        "--target_model_path",
        target_model_path,
    ]
    if overwrite:
        command.append("--overwrite")

    environment = dict(os.environ)
    environment["TOKENIZERS_PARALLELISM"] = "false"
    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write("COMMAND " + " ".join(command) + "\n")
        log_handle.flush()
        process = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if process.returncode != 0:
        raise RuntimeError(
            f"{method} sweep failed with code {process.returncode}; "
            f"see {log_path}"
        )


def python_executable() -> str:
    return str(PYTHON if PYTHON.exists() else Path(sys.executable))
