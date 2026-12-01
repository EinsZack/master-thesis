from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_ROOT = PROJECT_ROOT / "v3PaperPic"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from common.gpu import assert_loaded_models_on_cuda, require_gpu
from common.result_io import write_json, write_jsonl


ROOT = V3_ROOT / "scorer_calibration"
TRAIN_SAMPLE = (
    V3_ROOT / "configs" / "samples" / "calibration_train_64_4d.json"
)
EVAL_SAMPLE = (
    V3_ROOT / "configs" / "samples" / "calibration_eval_32_4d.json"
)
CHECKPOINT = ROOT / "results" / "statespec_v3_online_checkpoint.pt"
TRAIN_RESULT = ROOT / "results" / "train_result.jsonl"
EVAL_RESULT = ROOT / "results" / "eval_result.jsonl"
PREDICTIONS = ROOT / "results" / "heldout_predictions.jsonl"


def policy_hash(module, policy) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(
            tensor.detach().cpu().contiguous().numpy().tobytes()
        )
    return digest.hexdigest()


def run_dataset(
    module,
    *,
    sample_path: Path,
    output_path: Path,
    method_id: str,
) -> None:
    if output_path.exists():
        output_path.unlink()
    module.run_dataset_eval(
        sample_json=str(sample_path),
        dataset="gsm8k",
        target_token_budget=40,
        confidence_threshold=0.3,
        allocate_mode="reward",
        max_new_tokens=96,
        condition_seed=42,
        d_min=1,
        d_max=8,
        verbose_per_sample=False,
        output_jsonl=str(output_path),
        method_id=method_id,
        latency_count_mode="actual",
        tree_width_mode="fitted",
        tree_constructor="v3",
        v3_policy_path=None,
        v3_online_update=True,
        v3_online_lr=1e-3,
        v3_online_steps=1,
        v3_online_max_examples=256,
        v3_online_positive_weight=2.0,
    )


def main() -> None:
    generated_at = datetime.now(timezone.utc).isoformat()
    ROOT.joinpath("results").mkdir(parents=True, exist_ok=True)
    preflight = require_gpu(min_free_mb=8_000)

    import edge_cloud_sim as module

    assert_loaded_models_on_cuda(module)
    random.seed(42)
    module.torch.manual_seed(42)
    module.torch.cuda.manual_seed_all(42)
    module._V3_POLICY_CACHE.clear()
    module._V3_OPTIMIZER_CACHE.clear()

    run_dataset(
        module,
        sample_path=TRAIN_SAMPLE,
        output_path=TRAIN_RESULT,
        method_id="statespec_v3_calibration_train",
    )
    policy = module.get_v3_policy(None)
    hash_after_training = policy_hash(module, policy)
    module.torch.save(
        {
            "state_dict": policy.state_dict(),
            "feature_dim": module.V3_POLICY_FEATURE_DIM,
            "train_sample": str(TRAIN_SAMPLE),
            "online_lr": 1e-3,
            "online_positive_weight": 2.0,
            "online_steps": 1,
            "hash": hash_after_training,
        },
        CHECKPOINT,
    )

    predictions = []
    feedback_round = 0
    original_update = module.update_v3_policy_online

    def capture_without_update(
        *,
        policy_path,
        features,
        labels,
        lr,
        steps,
        max_examples,
        positive_weight,
    ):
        nonlocal feedback_round
        frozen_policy = module.get_v3_policy(policy_path)
        if features:
            x = module.torch.tensor(
                features,
                dtype=module.torch.float32,
                device=module.device,
            )
            with module.torch.no_grad():
                logits = frozen_policy(x)
                scores = module.torch.sigmoid(logits).detach().cpu().tolist()
                logit_values = logits.detach().cpu().tolist()
            for node_index, (score, logit, label, feature) in enumerate(
                zip(scores, logit_values, labels, features)
            ):
                predictions.append(
                    {
                        "feedback_round": feedback_round,
                        "node_index": node_index,
                        "score": float(score),
                        "logit": float(logit),
                        "label": int(label),
                        "features": [float(value) for value in feature],
                        "recorded_at_utc": generated_at,
                    }
                )
        feedback_round += 1
        # Returning zero examples keeps the core aggregate honest: the held-out
        # pass invokes the feedback hook but performs no optimizer update.
        return {"examples": 0, "positive_examples": 0, "loss": 0.0}

    module.update_v3_policy_online = capture_without_update
    try:
        run_dataset(
            module,
            sample_path=EVAL_SAMPLE,
            output_path=EVAL_RESULT,
            method_id="statespec_v3_calibration_eval_frozen",
        )
    finally:
        module.update_v3_policy_online = original_update

    hash_after_evaluation = policy_hash(module, policy)
    if hash_after_evaluation != hash_after_training:
        raise RuntimeError(
            "The scorer changed during frozen held-out evaluation"
        )
    if not predictions:
        raise RuntimeError("No held-out node predictions were captured")
    labels = [row["label"] for row in predictions]
    if min(labels) == max(labels):
        raise RuntimeError("Held-out labels contain only one class")

    write_jsonl(PREDICTIONS, predictions)
    write_json(
        ROOT / "results" / "calibration_manifest.json",
        {
            "experiment": "scorer_calibration",
            "generated_at_utc": generated_at,
            "train_split": str(TRAIN_SAMPLE.relative_to(PROJECT_ROOT)),
            "heldout_split": str(EVAL_SAMPLE.relative_to(PROJECT_ROOT)),
            "checkpoint": str(CHECKPOINT.relative_to(PROJECT_ROOT)),
            "checkpoint_hash": hash_after_training,
            "evaluation_hash": hash_after_evaluation,
            "frozen_evaluation": True,
            "heldout_nodes": len(predictions),
            "heldout_positive_nodes": sum(labels),
            "heldout_feedback_rounds": feedback_round,
            "gpu_preflight": preflight,
            "model_pair": (
                "Qwen2.5-0.5B-Instruct+Qwen2.5-1.5B-Instruct"
            ),
            "max_new_tokens": 96,
            "budget": 40,
            "seed": 42,
            "online_positive_weight": 2.0,
        },
    )
    print(PREDICTIONS)


if __name__ == "__main__":
    main()
