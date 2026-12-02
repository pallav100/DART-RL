"""Run by laser.inference as a subprocess: python vllm_worker.py model prompts.json out.json max_new max_len"""
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams  # noqa: E402

model, prompts_file, out_file, max_new, max_len = sys.argv[1:6]
prompts = json.load(open(prompts_file, encoding="utf-8"))
llm = LLM(model=model, dtype="half", max_model_len=int(max_len), gpu_memory_utilization=0.6)   # T4: no bfloat16; leave room for the CUDA context
outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=int(max_new)))
json.dump([o.outputs[0].text for o in outputs], open(out_file, "w", encoding="utf-8"), ensure_ascii=False)
