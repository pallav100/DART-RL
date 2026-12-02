"""Exact-match reward for math / reasoning tasks with a single final answer."""
import re

from ..registry import register_formatter, register_reward

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def extract_answer(text: str):
    """The final answer: after '####', else inside \\boxed{...}, else the last number."""
    if "####" in text:
        text = text.split("####")[-1]
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed:
        text = boxed[-1]
    nums = re.findall(_NUM, text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def same_number(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


@register_reward("math_exact")
def math_exact(record, response, format_bonus=0.0):
    """1.0 if the extracted final answer equals record['meta']['answer']; optional bonus for writing '####'."""
    ok = same_number(extract_answer(response), record["meta"]["answer"])
    return float(ok) + (format_bonus if "####" in response and ok else 0.0)


@register_formatter("gsm8k")
def gsm8k(row):
    """openai/gsm8k rows: question + worked answer ending in '#### <number>'."""
    return {"prompt": f"Question: {row['question']}\nAnswer step by step, then finish with '#### <number>'.\n",
            "response": row["answer"].strip(),
            "meta": {"answer": extract_answer(row["answer"])}}
