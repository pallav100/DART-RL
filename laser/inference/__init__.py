"""Greedy batch generation. `hf` runs anywhere; `vllm` (CUDA only) is much faster and runs in a subprocess
so all GPU memory is released when it exits."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ..models import free_gpu, get_device, get_dtype, load_model, load_tokenizer, log


def generate(model_path, prompts, backend="auto", max_new_tokens=1024, max_model_len=4096, batch_size=8):
    if backend == "auto":
        backend = "vllm" if _vllm_usable() else "hf"
    log(f"generating {len(prompts)} responses with {backend}")
    free_gpu()                                   # vLLM needs the GPU free; training may have left cached memory
    try:
        return (_vllm if backend == "vllm" else _hf)(model_path, prompts, max_new_tokens, max_model_len, batch_size)
    finally:
        free_gpu()


def _vllm_usable():
    import importlib.util
    import torch
    return torch.cuda.is_available() and importlib.util.find_spec("vllm") is not None


def _worker_env():
    """vLLM runs single-process; nvidia-cutlass-dsl exposes `cutlass` through a .pth file that only a fresh interpreter reads."""
    env = {**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    try:
        import nvidia_cutlass_dsl
        extra = os.path.join(nvidia_cutlass_dsl.__path__[0], "dsl_packages")
        env["PYTHONPATH"] = extra + os.pathsep + env.get("PYTHONPATH", "")
    except ImportError:
        pass
    return env


def _vllm(model_path, prompts, max_new_tokens, max_model_len, batch_size):
    with tempfile.TemporaryDirectory() as tmp:
        pf, of = Path(tmp) / "prompts.json", Path(tmp) / "out.json"
        pf.write_text(json.dumps(prompts), encoding="utf-8")
        subprocess.run([sys.executable, str(Path(__file__).with_name("vllm_worker.py")),
                        str(model_path), str(pf), str(of), str(max_new_tokens), str(max_model_len)], check=True, env=_worker_env())
        return json.loads(of.read_text(encoding="utf-8"))


def _hf(model_path, prompts, max_new_tokens, max_model_len, batch_size):
    import torch
    device = get_device()
    tok = load_tokenizer(model_path, padding_side="left")
    model = load_model(model_path, get_dtype("auto", device), device).eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # similar lengths per batch = less padding
    out = [""] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for i, text in zip(idx, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[i] = text
    del model
    return out
