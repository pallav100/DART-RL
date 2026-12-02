"""IFEval: Google's official instruction checkers (experiments/ifeval_lora_grpo/eval/), used as a verifiable reward and as a benchmark."""
import functools
import importlib.util
import sys
import types

from ..paths import EVAL_DIR
from ..registry import register_formatter, register_reward


def load_lib():
    """The official modules import each other as `instruction_following_eval.<module>`; that folder is that package."""
    if "instruction_following_eval" not in sys.modules:
        pkg = types.ModuleType("instruction_following_eval")
        pkg.__path__ = [str(EVAL_DIR)]
        sys.modules["instruction_following_eval"] = pkg
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0      # the language checker is random otherwise
    from instruction_following_eval import evaluation_lib
    return evaluation_lib


@functools.cache
def load_report_helpers():
    """instruction_accuracy / compositional_decay from experiments/ifeval_lora_grpo/eval/evaluation.py (the benchmark CLI), not duplicated."""
    spec = importlib.util.spec_from_file_location("ifeval_report", EVAL_DIR / "evaluation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def input_example(record):
    m = record["meta"]
    return load_lib().InputExample(key=m["key"], instruction_id_list=m["instruction_id_list"],
                                   prompt=record["prompt"], kwargs=m["kwargs"])


@register_formatter("ifeval_like")
def ifeval_like(row):
    """HuggingFaceH4/ifeval-like-data rows (chat-style prompt, a reference response, the checks)."""
    return {"prompt": row["prompt"][0]["content"], "response": row["response"],
            "meta": {"key": row["key"], "instruction_id_list": row["instruction_id_list"],
                     "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]]}}


@register_formatter("ifeval_benchmark")
def ifeval_benchmark(row):
    """google/IFEval ifeval_input_data.jsonl rows."""
    return {"prompt": row["prompt"],
            "meta": {"key": row["key"], "instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]}}


@register_reward("ifeval_strict")
def ifeval_strict(record, response, mode="fraction", all_weight=0.5):
    """Official strict check. mode: 'fraction' = share of instructions followed; 'all' = 1 only if every one is;
    'blend' = (1 - all_weight) * fraction + all_weight * all."""
    try:
        followed = load_lib().test_instruction_following_strict(
            input_example(record), {record["prompt"]: response}).follow_instruction_list
    except Exception:    # a checker that cannot handle an odd response counts as not followed
        return 0.0
    fraction, everything = sum(followed) / len(followed), float(all(followed))
    if mode == "all":
        return everything
    if mode == "blend":
        return (1 - all_weight) * fraction + all_weight * everything
    return fraction
