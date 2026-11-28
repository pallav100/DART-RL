"""Single source of truth for where things live in the project.

    dataset/<dataset_name>/...            local files for each dataset
    model_checkpoints/qwen_1.5b_pretrained   the pretrained base model
    model_checkpoints/qwen_1.5b_ft_0001, _0002, ...   fine-tuned versions (auto-incrementing)
    inference_results/*.parquet           batch inference outputs
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
CHECKPOINT_ROOT = PROJECT_ROOT / "model_checkpoints"
INFERENCE_RESULTS_DIR = PROJECT_ROOT / "inference_results"
EVAL_DIR = PROJECT_ROOT / "eval"
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"

BASE_MODEL_DIR = CHECKPOINT_ROOT / "qwen_1.5b_pretrained"
FINETUNED_PREFIX = "qwen_1.5b_ft"

""" TO BE removed"""
def next_checkpoint_dir(prefix: str = FINETUNED_PREFIX) -> Path:
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    while True:
        used = [
            int(p.name[len(prefix) + 1 :])
            for p in CHECKPOINT_ROOT.glob(f"{prefix}_*")
            if p.name[len(prefix) + 1 :].isdigit()
        ]
        candidate = CHECKPOINT_ROOT / f"{prefix}_{max(used, default=0) + 1:04d}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue  # another process took it; recompute
