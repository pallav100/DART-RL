"""Example of a different task: grade-school math (GSM8K), showing the extension points, all defined HERE:
  - data cleanup            DatasetSpec(clean=drop_unparseable)
  - a custom reward         @register_reward("math_with_brevity")   (swap it in with reward=...)
  - extra eval metrics      @register_metric + EvalSpec(metrics=[...])
  - a GRPO flavour          Stage(overrides={"advantages": clipped_advantages})
  - between-stage steps     Stage(before=..., after=...)
Models and datasets are Hugging Face links.
"""
import re

from laser import DatasetSpec, EvalSpec, Experiment, Stage, register_metric, register_reward
from laser.methods.grpo import default_advantages
from laser.rewards.math import extract_answer, same_number


@register_reward("math_with_brevity")
def math_with_brevity(record, response, length_penalty=0.0005):
    """Correct = 1, minus a small penalty per word so the policy does not ramble."""
    ok = same_number(extract_answer(response), record["meta"]["answer"])
    return float(ok) - length_penalty * len(response.split())


def drop_unparseable(records):
    """Data cleanup: keep only rows whose ground-truth answer is a number."""
    return [r for r in records if r["meta"]["answer"] is not None]


@register_metric("avg_words")
def avg_words(records, responses):
    """Extra evaluation metric: average response length in words."""
    return {"avg_words": sum(len(r.split()) for r in responses) / len(responses)}


@register_metric("has_final_marker")
def has_final_marker(records, responses):
    """Extra evaluation metric: share of responses that end with '#### <number>' as the prompt asks."""
    return {"has_final_marker": sum(bool(re.search(r"####\s*-?\d", r)) for r in responses) / len(responses)}


def clipped_advantages(rewards, params):
    """A GRPO flavour: the built-in group-normalised advantage, clipped to [-2, 2] so one outlier cannot dominate a step."""
    return default_advantages(rewards, params).clamp(-2.0, 2.0)


def log_stage_start(info):
    """Between-stage step: runs before the stage trains."""
    print(f"[hook] starting '{info['stage']}' from {info['start_model']} on {len(info['records'])} records")


def log_stage_end(info):
    """Between-stage step: runs after the checkpoint is saved."""
    print(f"[hook] '{info['stage']}' saved to {info['checkpoint']} in {info['result'].get('train_seconds', 0):.0f}s")


def gsm8k(split, clean=None):
    return DatasetSpec(repo_id="openai/gsm8k", files=f"main/{split}-00000-of-00001.parquet", name="gsm8k",
                       format="gsm8k", clean=clean)


experiment = Experiment(
    name="gsm8k_grpo",
    title="Math Reasoning: SFT + GRPO on GSM8K",
    description="Math reasoning: SFT on worked solutions, then GRPO with an exact-match reward (try reward='math_with_brevity').",
    tags=["math", "reasoning", "rl"],
    base_model="Qwen/Qwen2.5-0.5B",
    stages=[
        Stage("sft", "lora_sft", dataset=gsm8k("train", drop_unparseable), params=dict(epochs=1, max_len=512),
              before=log_stage_start, after=log_stage_end),
        Stage("grpo", "grpo", dataset=gsm8k("train", drop_unparseable), reward="math_exact",
              params=dict(steps=100, prompts_per_step=8, group_size=8, max_new_tokens=300),
              overrides={"advantages": clipped_advantages}, before=log_stage_start, after=log_stage_end),
    ],
    eval=EvalSpec(dataset=gsm8k("test"), evaluator="reward_mean", params=dict(reward="math_exact"), max_new_tokens=300,
                  metrics=["avg_words", "has_final_marker"]),
)
