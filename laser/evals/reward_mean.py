from ..registry import REWARDS, register_evaluator
from ..spec import EvalResult


@register_evaluator("reward_mean")
def reward_mean(records, responses, reward, reward_params=None, pass_threshold=1.0):
    """Mean of any registered reward over the eval set, and the share scoring >= pass_threshold (accuracy for 0/1 rewards)."""
    fn = REWARDS.get(reward)
    scores = [float(fn(r, resp, **(reward_params or {}))) for r, resp in zip(records, responses)]
    passed = [s >= pass_threshold for s in scores]
    return EvalResult(metrics={"reward_mean": sum(scores) / len(scores), "accuracy": sum(passed) / len(passed)},
                      details={"scores": scores}, per_record_pass=passed)
