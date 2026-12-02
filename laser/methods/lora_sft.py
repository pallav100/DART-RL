"""LoRA supervised fine-tuning: loss on the response tokens of (prompt, response) records."""
import json
import random
from datetime import datetime

import torch

from ..models import attach_lora, get_device, get_dtype, load_model, load_tokenizer, log, save_merged
from ..registry import register_method

DEFAULTS = dict(epochs=2, max_steps=None, batch_size=4, grad_accum=4, lr=1e-4, rank=16, alpha=32,
                dropout=0.05, max_len=1024, dtype="auto")
SMOKE = dict(epochs=1, max_steps=2, batch_size=2, grad_accum=1, max_len=256)


def build_example(tok, prompt, response, max_len):
    """prompt ids + response ids + eos, with -100 labels on the prompt. None if longer than max_len."""
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    r = tok(response, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(p) + len(r) > max_len:
        return None
    return {"input_ids": p + r, "labels": [-100] * len(p) + r}


def collate(batch, pad_id, device):
    n = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        k = len(x["input_ids"])
        ids[i, :k], labels[i, :k], mask[i, :k] = torch.tensor(x["input_ids"]), torch.tensor(x["labels"]), 1
    return {"input_ids": ids.to(device), "labels": labels.to(device), "attention_mask": mask.to(device)}


@register_method("lora_sft", defaults=DEFAULTS, smoke=SMOKE, needs=["prompt", "response"],
                 description="LoRA supervised fine-tuning on prompt/response pairs.")
def lora_sft(ctx):
    from transformers import get_cosine_schedule_with_warmup
    a = ctx.params
    random.seed(ctx.seed)
    torch.manual_seed(ctx.seed)
    device = get_device()
    dtype = get_dtype(a["dtype"], device)
    tok = load_tokenizer(ctx.model_path)
    examples = [build_example(tok, r["prompt"], r["response"], a["max_len"]) for r in ctx.records]
    train = [e for e in examples if e is not None]
    log(f"{len(train)} examples kept, {len(examples) - len(train)} dropped (longer than {a['max_len']} tokens)")
    group = a["batch_size"] * a["grad_accum"]
    steps_per_epoch = len(train) // group
    if steps_per_epoch == 0:
        raise SystemExit(f"Only {len(train)} examples, fewer than one optimizer step needs ({group})")
    total = a["max_steps"] or steps_per_epoch * a["epochs"]

    model = load_model(ctx.model_path, dtype, device)
    model.config.use_cache = False
    model = attach_lora(model, a["rank"], a["alpha"], a["dropout"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a["lr"], weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * total)), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and device == "cuda"))

    history, step, started = [], 0, datetime.now()
    model.train()
    for epoch in range(a["epochs"]):
        order = list(range(len(train)))
        random.shuffle(order)
        for g in range(steps_per_epoch):
            if step >= total:
                break
            idx = order[g * group:(g + 1) * group]
            loss_sum = 0.0
            for m in range(a["grad_accum"]):
                micro = [train[i] for i in idx[m * a["batch_size"]:(m + 1) * a["batch_size"]]]
                loss = model(**collate(micro, tok.pad_token_id, device)).loss / a["grad_accum"]
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            history.append({"step": step, "epoch": epoch + 1, "loss": loss_sum, "lr": sched.get_last_lr()[0]})
            if step % 10 == 0 or step in (1, total):
                log(f"epoch {epoch + 1} step {step}/{total} loss {loss_sum:.4f}")
        if step >= total:
            break
    seconds = (datetime.now() - started).total_seconds()
    save_merged(model, tok, ctx.out_dir, ctx.model_path)
    return {"train_examples": len(train), "optimizer_steps": step, "train_seconds": seconds, "history": history}
