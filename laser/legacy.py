"""Import the results of the original notebook-era run (benchmarks/*.json) as a run of ifeval_lora_grpo,
so they show up in the UI and in `compare` next to new runs. The benchmark files are copied, not changed."""
import json
from pathlib import Path

from .paths import RUNS_DIR, ROOT

LABELS = {"qwen_1.5b_pretrained": "base", "qwen_1.5b_ft_lora": "lora", "qwen_1.5b_grpo_0001": "grpo"}


def import_benchmarks(experiment="ifeval_lora_grpo", run_id="original_run"):
    from .runner import _config_dict, load_experiment
    bench = ROOT / "benchmarks"
    from .datasets.hub import Dataset
    order = Dataset.from_hub("google/IFEval", "ifeval_input_data.jsonl").column("prompt")
    run = RUNS_DIR / experiment / run_id
    summary = {}
    for model, label in LABELS.items():
        reports = sorted(bench.glob(f"benchmark_{model}_*.json"))
        if not reports:
            continue
        rep = json.loads(reports[-1].read_text())
        m, per = {}, {}
        for mode in ("strict", "loose"):
            m[f"prompt_acc_{mode}"] = rep["prompt_level_accuracy"][mode]["accuracy"]
            m[f"instruction_acc_{mode}"] = rep["instruction_level_accuracy"]["overall"][mode]["accuracy"]
        for kinds, v in rep["compositional_decay_strict"].items():
            m[f"decay_{kinds}_kinds_strict"] = v["accuracy"]
        strict = {}
        for line in (bench / rep["per_prompt_results"]["strict"]).read_text().splitlines():
            row = json.loads(line)
            strict[row["prompt"]] = row["follow_all_instructions"]
        out = run / "benchmarks" / label
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps({
            "label": label, "model": model, "imported_from": reports[-1].name, "metrics": m,
            "details": {k: {i: v["strict"]["accuracy"] for i, v in rep["instruction_level_accuracy"]["per_instruction"].items()}
                        for k in ["per_instruction_strict"]},
            "per_record_pass": [strict[p] for p in order]}, indent=2))
        summary[label] = m
    cfg = _config_dict(load_experiment(experiment), [], False)
    cfg["imported_from"] = "benchmarks/"
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    (run / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    return run, sorted(summary)
