"""Evaluators: `fn(records, responses, **params) -> EvalResult | {metric: value}`. Responses come from the
runner (the model is run once per evaluation and the responses are saved), so an evaluator only scores text."""
from . import ifeval, reward_mean  # noqa: F401
