"""The declarative pieces an experiment.py is built from.

Standard record (what every dataset formatter produces, what methods and rewards consume):
    prompt    str   the model input
    response  str   target text            (lora_sft)
    chosen / rejected  str                 (dpo)
    meta      dict  anything the reward or metric needs (ground-truth answer, instruction ids, ...)
    image     any   optional, reserved for multimodal methods
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

Ref = Union[str, Callable]   # a registered name, or a function defined right in experiment.py


HF_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


@dataclass
class DatasetSpec:
    """A file (or files) of a Hugging Face dataset repo; read through the Hugging Face cache."""
    repo_id: str                      # "HuggingFaceH4/ifeval-like-data"
    files: Union[str, list]           # path(s) inside the repo: .jsonl, .csv or .parquet
    name: Optional[str] = None        # short label (default: derived from repo_id)
    format: Ref = "identity"          # raw row -> standard record; a built-in name or your own function (None drops the row)
    clean: Optional[Callable] = None  # your data cleanup: list[record] -> list[record] (filter, dedupe, fix, ...)
    limit: Optional[int] = None

    def __post_init__(self):
        if not HF_ID.match(self.repo_id):
            raise ValueError(f"dataset repo_id must be a Hugging Face 'owner/name', got '{self.repo_id}'")
        self.name = self.name or self.repo_id.split("/")[-1].lower().replace("-", "_")


@dataclass
class Stage:
    name: str                         # also the checkpoint folder name; unique within the experiment
    method: Ref                       # "lora_sft" | "grpo" | "dpo" | your own algorithm
    dataset: Optional[DatasetSpec] = None
    reward: Optional[Ref] = None      # for RL methods: a built-in or your own reward function
    reward_params: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)       # hyper-parameters, override the method defaults
    start_from: Optional[str] = None  # "base", an earlier stage name, or a Hugging Face checkpoint "owner/name"; default: previous stage
    push_to: Optional[str] = None     # Hugging Face model repo "owner/name" to upload this stage's checkpoint to (needs HF_TOKEN)
    before: Optional[Callable] = None   # before(info): runs before training. info: stage, run_dir, start_model, params, records
    after: Optional[Callable] = None    # after(info): runs once the checkpoint is saved (log, copy, extra files). info adds checkpoint, result
    overrides: dict = field(default_factory=dict)    # replace parts of a built-in method, e.g. {"advantages": fn} for grpo
    eval: bool = True                 # evaluate this stage's checkpoint? False skips it (e.g. an intermediate stage)
    metrics: list = field(default_factory=list)      # extra metrics measured only for THIS stage (names or functions)
    exclude_metrics: list = field(default_factory=list)   # metric names to leave out of this stage's results (they make no sense here)

    def __post_init__(self):
        for label, v in (("start_from", self.start_from), ("push_to", self.push_to)):
            if v and label == "push_to" and not HF_ID.match(v):
                raise ValueError(f"stage '{self.name}': push_to must be a Hugging Face 'owner/name', got '{v}'")


@dataclass
class EvalSpec:
    """Evaluation is fixed framework code: the same generation (greedy, vLLM on GPU) and a built-in evaluator."""
    dataset: DatasetSpec
    evaluator: str = "reward_mean"    # a built-in: "ifeval" | "reward_mean"
    params: dict = field(default_factory=dict)       # e.g. reward="math_exact" for reward_mean
    max_new_tokens: int = 1024
    max_model_len: int = 4096
    metrics: list = field(default_factory=list)      # extra metrics for EVERY evaluation, base included: names or functions fn(records, responses) -> dict
    after: Optional[Callable] = None  # after(info): runs after each evaluation. info: label, metrics, run_dir
    before_training: bool = True      # also evaluate the base model, so results have a baseline


@dataclass
class Experiment:
    name: str
    base_model: str                   # Hugging Face model id "owner/name"
    stages: list
    eval: EvalSpec
    title: str = ""                  # readable display name (the UI shows it; `name` stays the folder id)
    description: str = ""
    tags: list = field(default_factory=list)
    seed: int = 0

    def __post_init__(self):
        self.title = self.title or self.name.replace("_", " ").title()
        if not HF_ID.match(self.base_model):
            raise ValueError(f"base_model must be a Hugging Face 'owner/name', got '{self.base_model}'")
        names = [s.name for s in self.stages]
        if len(set(names)) != len(names) or {"base"} & set(names):
            raise ValueError(f"stage names must be unique and not 'base': {names}")


@dataclass
class EvalResult:
    metrics: dict                     # flat {name: float}; these are what `compare` shows
    details: dict = field(default_factory=dict)
    per_record_pass: Optional[list] = None   # list[bool], enables paired significance tests in `compare`


def ref_name(x: Any) -> Any:
    return x if isinstance(x, str) or x is None else getattr(x, "__name__", repr(x))
