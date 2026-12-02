"""Where things live. Everything the framework writes goes under runs/<experiment>/<run_id>/."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = ROOT / "experiments"
RUNS_DIR = ROOT / "runs"
EVAL_DIR = EXPERIMENTS_DIR / "ifeval_lora_grpo" / "eval"   # Google's official IFEval scorer, kept as-is
