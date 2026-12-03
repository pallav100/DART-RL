"""The orchestrator: run an experiment's stages in order, evaluate after each, save everything under
runs/<experiment>/<run_id>/

    config.json                      the resolved experiment (with overrides)
    stages/<stage>/checkpoint/       merged model       stages/<stage>/result.json  training summary + history
    benchmarks/<label>/responses.jsonl  model outputs   benchmarks/<label>/metrics.json  metrics (label = "base" or a stage name)
    benchmark_summary.json           {label: metrics}   -> what `compare` reads
A finished stage or evaluation is skipped when you re-run with the same --run_id (resume).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import datasets, evals, methods, rewards  # noqa: F401  (register the built-ins)
from .inference import generate
from .models import free_gpu, log, resolve_model
from .paths import EXPERIMENTS_DIR, RUNS_DIR
from .registry import EVALUATORS, METHODS, METRICS, REWARDS
from .spec import EvalResult, Experiment, ref_name


def list_experiments() -> list[str]:
    return sorted(p.parent.name for p in EXPERIMENTS_DIR.glob("*/experiment.py") if not p.parent.name.startswith("_"))


def load_experiment(name: str) -> Experiment:
    """Import experiments/<name>/experiment.py (which may register custom rewards, metrics, ...) and return its `experiment`."""
    path = EXPERIMENTS_DIR / name / "experiment.py"
    if not path.exists():
        raise SystemExit(f"no experiment '{name}'. Found: {list_experiments()}")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.experiment


def _coerce(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def apply_overrides(exp: Experiment, overrides: list[str], smoke: bool):
    """--set grpo.steps=100 --set eval.max_new_tokens=512 ; smoke shrinks data and training to a few steps."""
    for st in exp.stages:
        meta = METHODS.meta[ref_name(st.method)] if isinstance(st.method, str) else {}
        st.params = {**st.params, **meta.get("smoke", {})} if smoke else st.params
        if smoke:
            for ds in (st.dataset,):
                if ds:
                    ds.limit = min(ds.limit or 10**9, 16)
    if smoke:
        exp.eval.dataset.limit = min(exp.eval.dataset.limit or 10**9, 4)
        exp.eval.max_new_tokens = min(exp.eval.max_new_tokens, 32)
    for item in overrides:
        key, value = item.split("=", 1)
        target, param = key.split(".", 1)
        if target == "eval":
            setattr(exp.eval, param, _coerce(value))
        else:
            stage = next((s for s in exp.stages if s.name == target), None)
            if stage is None:
                raise SystemExit(f"--set {item}: no stage '{target}' (stages: {[s.name for s in exp.stages]})")
            stage.params[param] = _coerce(value)


def _config_dict(exp, overrides, smoke):
    d = asdict(exp)
    d["overrides"], d["smoke"] = overrides, smoke
    return json.loads(json.dumps(d, default=ref_name))


def _evaluate(exp, label, model_path, run_dir, records, summary, extra=(), exclude=()):
    """extra: metrics added for this evaluation only (on top of EvalSpec.metrics); exclude: metric names dropped from it."""
    out = run_dir / "benchmarks" / label
    mfile = out / "metrics.json"
    if mfile.exists():
        log(f"eval '{label}' already done, skipping")
        summary[label] = json.loads(mfile.read_text())["metrics"]
        return
    out.mkdir(parents=True, exist_ok=True)
    e = exp.eval
    responses = generate(model_path, [r["prompt"] for r in records], "auto", e.max_new_tokens, e.max_model_len)
    with (out / "responses.jsonl").open("w", encoding="utf-8") as f:
        for r, resp in zip(records, responses):
            f.write(json.dumps({**r, "response": resp}, ensure_ascii=False, default=str) + "\n")
    res = EVALUATORS.get(e.evaluator)(records, responses, **e.params)
    res = res if isinstance(res, EvalResult) else EvalResult(metrics=dict(res))
    for metric in [*e.metrics, *extra]:          # EvalSpec.metrics for every evaluation, plus this stage's own
        res.metrics.update(METRICS.get(metric)(records, responses))
    res.metrics = {k: v for k, v in res.metrics.items() if k not in exclude}
    mfile.write_text(json.dumps({"label": label, "model": str(model_path), "metrics": res.metrics,
                                 "details": res.details, "per_record_pass": res.per_record_pass}, indent=2))
    summary[label] = res.metrics
    if e.after:
        e.after({"label": label, "metrics": res.metrics, "run_dir": run_dir})
    log(f"eval '{label}': " + ", ".join(f"{k}={v:.3f}" for k, v in list(res.metrics.items())[:4]))


def push_checkpoint(ckpt: Path, repo_id: str):
    """Upload a stage's checkpoint to the Hugging Face model repo named in the experiment (token: HF_TOKEN env var or Colab secret)."""
    import os
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            raise SystemExit(f"push_to={repo_id}: set HF_TOKEN (a write token) to upload checkpoints")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(ckpt), repo_id=repo_id, repo_type="model")
    log(f"uploaded {ckpt.parent.name} to https://huggingface.co/{repo_id}")


def select_phases(exp: Experiment, stages):
    """stages: None (everything) or tokens: 'base' / 'eval:base' (score the base model), '<stage>' (train + score it),
    'train:<stage>' (train only), 'eval:<stage>' (score only). Returns (train(name), evaluate(label))."""
    sel, names = set(stages or []), {s.name for s in exp.stages}
    for t in sel:
        kind, _, name = t.rpartition(":")
        if (kind not in ("", "train", "eval")) or name not in names | {"base"} or (kind == "train" and name == "base"):
            raise SystemExit(f"--stages {t}: use base, <stage>, train:<stage> or eval:<stage> (stages: {sorted(names)})")
    return (lambda n: not sel or n in sel or f"train:{n}" in sel), (lambda n: not sel or n in sel or f"eval:{n}" in sel)


def run_experiment(exp: Experiment, run_id=None, overrides=(), smoke=False, stages=None, skip_eval=False) -> Path:
    overrides = list(overrides)
    apply_overrides(exp, overrides, smoke)
    run_id = run_id or datetime.now().strftime("%Y%m%dT%H%M%S") + ("_smoke" if smoke else "")
    run_dir = RUNS_DIR / exp.name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(_config_dict(exp, overrides, smoke), indent=2))
    sfile = run_dir / "benchmark_summary.json"
    summary = json.loads(sfile.read_text()) if sfile.exists() else {}
    log(f"run {exp.name}/{run_id}")
    train, evaluate = select_phases(exp, stages)

    base = resolve_model(exp.base_model)
    eval_records = None if skip_eval else datasets.build_records(exp.eval.dataset)
    if eval_records is not None and exp.eval.before_training and evaluate("base"):
        _evaluate(exp, "base", base, run_dir, eval_records, summary)
        sfile.write_text(json.dumps(summary, indent=2))

    checkpoints, previous = {"base": base}, "base"
    for st in exp.stages:
        start = st.start_from or previous
        ckpt = run_dir / "stages" / st.name / "checkpoint"
        if train(st.name):
            if "/" in start and start not in checkpoints:      # a Hugging Face checkpoint link, e.g. a LoRA model trained earlier
                checkpoints[start] = resolve_model(start)
            if start not in checkpoints:
                raise SystemExit(f"stage '{st.name}' starts from '{start}', which has not run (order matters)")
        checkpoints[st.name], previous = str(ckpt), st.name
        if train(st.name):
            done = ckpt.parent / "result.json"
            if done.exists():
                log(f"stage '{st.name}' already done, skipping")
            else:
                method = METHODS.get(st.method)
                name = ref_name(st.method)
                params = {**METHODS.meta.get(name, {}).get("defaults", {}), **st.params}
                reward = None
                if st.reward:
                    fn, rp = REWARDS.get(st.reward), st.reward_params
                    reward = lambda record, response, fn=fn, rp=rp: fn(record, response, **rp)
                records = datasets.build_records(st.dataset) if st.dataset else []
                allowed = METHODS.meta.get(name, {}).get("overridable", {})
                if set(st.overrides) - set(allowed):
                    raise SystemExit(f"stage '{st.name}': {name} cannot override {sorted(set(st.overrides) - set(allowed))}; it allows {sorted(allowed) or 'nothing'}")
                info = {"stage": st.name, "run_dir": run_dir, "start_model": checkpoints[start], "params": params, "records": records}
                if st.before:
                    st.before(info)
                log(f"stage '{st.name}' ({name}) from '{start}': {len(records)} records, params {params}")
                started = datetime.now()
                result = method(methods.StageContext(checkpoints[start], str(ckpt), records, params, exp.seed, reward, st.overrides))
                free_gpu()                       # the stage's model and optimizer are out of scope: hand the GPU back before evaluation
                result.update(stage=st.name, method=name, started_from=start, params=params,
                              wall_seconds=(datetime.now() - started).total_seconds())
                done.write_text(json.dumps(result, indent=2, default=str))
                if st.after:
                    st.after({**info, "checkpoint": str(ckpt), "result": result})
            if st.push_to and not (ckpt.parent / "pushed.json").exists():
                push_checkpoint(ckpt, st.push_to)
                (ckpt.parent / "pushed.json").write_text(json.dumps({"repo": st.push_to}))
        if eval_records is not None and st.eval and evaluate(st.name):
            _evaluate(exp, st.name, ckpt, run_dir, eval_records, summary, st.metrics, st.exclude_metrics)
            sfile.write_text(json.dumps(summary, indent=2))
    log(f"done: {run_dir}")
    return run_dir
