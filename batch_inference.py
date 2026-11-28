"""Greedy batch inference over a JSONL dataset, saved as JSONL shards in inference_results/.

    python batch_inference.py \
        --model_path model_checkpoints/qwen_1.5b_pretrained \
        --dataset_path dataset/ifeval/ifeval_input_data.jsonl

Each dataset row needs a "prompt" field. Every output line is the input row plus a "response"
field. Shards are named <model_name>_<run_timestamp>_<shard>.jsonl, where model_name is the model folder's name,
and stay under 5 MB.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from paths import INFERENCE_RESULTS_DIR

BATCH_SIZE = 8
SHARD_MAX_BYTES = 5 * 1024 * 1024


def generate(tokenizer, model, device, prompts):
    t0 = datetime.now()
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)  # includes copy to device
    t1 = datetime.now()
    with torch.no_grad():
        out = model.generate(**inputs, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    t2 = datetime.now()
    responses = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    t3 = datetime.now()
    print(
        f"[{t3:%Y-%m-%d %H:%M:%S}]   tokenize {(t1 - t0).total_seconds():.3f}s | "
        f"generate {(t2 - t1).total_seconds():.2f}s | decode {(t3 - t2).total_seconds():.3f}s"
    )
    return responses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dataset_path", required=True, help="local .jsonl file")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # decoder-only: generation continues from the last position
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16, device_map=device, local_files_only=True
    ).eval()

    with open(args.dataset_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    INFERENCE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_name = Path(args.model_path).resolve().name  # e.g. qwen_1.5b_pretrained
    run_id = f"{model_name}_{datetime.now():%Y%m%dT%H%M%S}"
    shard, shard_bytes, out_file = 0, 0, None
    total_generate_s = 0.0

    for start in range(0, 1, BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]
        gen_start = datetime.now()
        responses = generate(tokenizer, model, device, [r["prompt"] for r in batch])
        
        elapsed = (datetime.now() - gen_start).total_seconds()
        total_generate_s += elapsed
        print(f"generate took {elapsed:.2f}s ({elapsed / len(batch):.2f}s/prompt)")
        
        write_start = datetime.now()
        lines = [json.dumps({**r, "response": resp}, ensure_ascii=False) + "\n" for r, resp in zip(batch, responses)]
        size = sum(len(line.encode("utf-8")) for line in lines)

        if out_file is None or shard_bytes + size > SHARD_MAX_BYTES:  # start a new shard
            if out_file:
                out_file.close()
            out_file = open(INFERENCE_RESULTS_DIR / f"{run_id}_{shard:04d}.jsonl", "w", encoding="utf-8")
            shard, shard_bytes = shard + 1, 0

        out_file.writelines(lines)
        write_elapsed = (datetime.now() - write_start).total_seconds()
        print( 
        f"{min(start + BATCH_SIZE, len(records))}/{len(records)} done, "
        f"write took {write_elapsed:.2f}s")
        out_file.flush()  # results survive an interrupted run
        shard_bytes += size
        

    if out_file:
        out_file.close()
    print(
        f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Done: {shard} shard(s) in {INFERENCE_RESULTS_DIR}, "
        f"total generate time {total_generate_s:.1f}s ({total_generate_s / max(len(records), 1):.2f}s/prompt)"
    )


if __name__ == "__main__":
    main()
