"""GRPO (Group Relative Policy Optimization) with any registered reward.

Each step: sample prompts -> G responses per prompt from the current policy -> reward each -> advantage =
reward minus the mean of its own group -> update a LoRA adapter, with a KL penalty to the starting model
(the reference = the same model with the adapter switched off, so no second copy of the weights).
"""
import random
from datetime import datetime

import torch
import torch.nn.functional as F

from ..models import attach_lora, get_device, get_dtype, load_model, load_tokenizer, log, save_merged
from ..registry import register_method

DEFAULTS = dict(steps=200, prompts_per_step=4, group_size=8, max_new_tokens=512, temperature=1.0, top_p=1.0,
                scale_rewards="group", beta=0.04, clip_eps=0.2, num_iterations=1, loss_type="grpo",
                lr=1e-5, warmup_steps=5, max_grad_norm=1.0, micro_batch_size=2, rank=16, alpha=32,
                dropout=0.0, max_prompt_tokens=None, dtype="auto",
                dynamic_sampling=False, lookup_prompts=24, max_chunks=3, data_fraction=1.0)
SMOKE = dict(steps=2, prompts_per_step=2, group_size=2, max_new_tokens=16, micro_batch_size=2)


def default_advantages(rewards, a):
    """rewards [prompts, group] -> advantages [prompts, group]: reward minus the group mean, divided by the group std."""
    adv = rewards - rewards.mean(dim=1, keepdim=True)
    if a["scale_rewards"] == "group":
        adv = adv / (rewards.std(dim=1, keepdim=True) + 1e-4)
    return adv


class PromptStream:
    """Shuffled prompts, each drawn once per pass. data_fraction < 1 ends the run once that share has been drawn."""

    def __init__(self, items, rng, fraction=1.0):
        self.items, self.rng, self.drawn, self._order = items, rng, 0, []
        self.limit = None if fraction >= 1 else int(len(items) * fraction)

    @property
    def exhausted(self):
        return self.limit is not None and self.drawn >= self.limit

    def take(self, n):
        if self.exhausted:
            return []
        out = []
        while len(out) < n:
            if not self._order:
                self._order = list(range(len(self.items)))
                self.rng.shuffle(self._order)
            out.append(self.items[self._order.pop()])
        self.drawn += len(out)
        return out


def merge_parts(parts, pad_id):
    """Stack (prompt_ids, prompt_mask, comp, comp_mask, adv) pieces of different widths: prompts left padded, completions right padded."""
    plen, clen = max(p[0].shape[1] for p in parts), max(p[2].shape[1] for p in parts)
    left = lambda x, v: F.pad(x, (plen - x.shape[1], 0), value=v)
    right = lambda x, v: F.pad(x, (0, clen - x.shape[1]), value=v)
    return (torch.cat([left(p[0], pad_id) for p in parts]), torch.cat([left(p[1], 0) for p in parts]),
            torch.cat([right(p[2], pad_id) for p in parts]), torch.cat([right(p[3], 0) for p in parts]),
            torch.cat([p[4] for p in parts]))


@torch.no_grad()
def generate_group(model, tok, prompts, a, device):
    """a.group_size responses per prompt, rows ordered prompt 0 x G, prompt 1 x G, ..."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)   # left padded
    model.eval()
    out = model.generate(**enc, do_sample=True, temperature=a["temperature"], top_p=a["top_p"], top_k=0,
                         max_new_tokens=a["max_new_tokens"], num_return_sequences=a["group_size"],
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True)
    plen = enc["input_ids"].shape[1]
    prompt_ids = enc["input_ids"].repeat_interleave(a["group_size"], dim=0)
    prompt_mask = enc["attention_mask"].repeat_interleave(a["group_size"], dim=0)
    comp = out[:, plen:]
    n, length = comp.shape
    is_eos = comp == tok.eos_token_id
    first_eos = torch.where(is_eos.any(dim=1), is_eos.int().argmax(dim=1), torch.full((n,), length, device=device))
    mask = (torch.arange(length, device=device)[None, :] <= first_eos[:, None]).long()
    return prompt_ids, prompt_mask, comp, mask, is_eos.any(dim=1)


def completion_logps(model, prompt_ids, prompt_mask, comp, comp_mask, temperature):
    n = comp.shape[1]
    out = model(input_ids=torch.cat([prompt_ids, comp], dim=1), attention_mask=torch.cat([prompt_mask, comp_mask], dim=1),
                use_cache=False, logits_to_keep=n + 1)
    logits = out.logits[:, :-1, :].float() / temperature
    return torch.gather(logits, 2, comp.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def micro_batches(prompt_ids, prompt_mask, comp, comp_mask, size):
    for s in range(0, comp.shape[0], size):
        sl = slice(s, s + size)
        n = max(1, int(comp_mask[sl].sum(dim=1).max()))
        yield sl, (prompt_ids[sl], prompt_mask[sl], comp[sl, :n], comp_mask[sl, :n])


def loss_part(logps, old, ref, adv, mask, a, n_rows, n_tokens):
    mask = mask.float()
    ratio = torch.exp(logps - old)
    clipped_ratio = torch.clamp(ratio, 1 - a["clip_eps"], 1 + a["clip_eps"])
    adv = adv[:, None]
    per_token = -torch.min(ratio * adv, clipped_ratio * adv)
    kl = torch.zeros_like(per_token)
    if ref is not None:                              # k3 estimator of KL(policy || reference)
        d = ref - logps
        kl = torch.exp(d) - d - 1
        per_token = per_token + a["beta"] * kl
    per_token = per_token * mask
    if a["loss_type"] == "grpo":
        part = (per_token.sum(dim=1) / mask.sum(dim=1).clamp(min=1)).sum() / n_rows
    elif a["loss_type"] == "dapo":
        part = per_token.sum() / n_tokens
    else:                                            # dr_grpo
        part = per_token.sum() / (n_rows * a["max_new_tokens"])
    clipped = ((ratio != clipped_ratio).float() * mask).sum()
    return part, (kl * mask).sum().item(), clipped.item(), mask.sum().item()


@register_method("grpo", defaults=DEFAULTS, smoke=SMOKE, needs=["prompt", "reward"],
                 overridable={"advantages": "fn(rewards[P, G], params) -> advantages[P, G]", "loss": "fn(logps, old, ref, adv, mask, params, n_rows, n_tokens) -> (loss, kl_sum, clipped, tokens)"},
                 description="Group Relative Policy Optimization against a verifiable (or any) reward function.")
def grpo(ctx):
    from transformers import get_constant_schedule_with_warmup
    a = ctx.params
    if a["group_size"] < 2:
        raise SystemExit("group_size must be at least 2: advantages compare responses within a group")
    if ctx.reward is None:
        raise SystemExit("grpo needs a reward: set Stage(reward=...)")
    rng = random.Random(ctx.seed)
    random.seed(ctx.seed)
    torch.manual_seed(ctx.seed)
    device = get_device()
    dtype = get_dtype(a["dtype"], device)
    tok = load_tokenizer(ctx.model_path, padding_side="left")

    items = ctx.records
    if a["max_prompt_tokens"]:    # very long prompts pad whole generation batches and can run a T4 out of memory
        items = [r for r in items if len(tok(r["prompt"])["input_ids"]) <= a["max_prompt_tokens"]]
        log(f"{len(items)}/{len(ctx.records)} prompts within {a['max_prompt_tokens']} tokens")
    if len(items) < a["prompts_per_step"]:
        raise SystemExit(f"Only {len(items)} prompts, fewer than prompts_per_step {a['prompts_per_step']}")

    model = attach_lora(load_model(ctx.model_path, dtype, device), a["rank"], a["alpha"], a["dropout"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a["lr"], weight_decay=0.0)
    sched = get_constant_schedule_with_warmup(opt, a["warmup_steps"])
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and device == "cuda"))
    P, G = a["prompts_per_step"], a["group_size"]
    advantages_fn = (ctx.overrides or {}).get("advantages", default_advantages)
    loss_fn = (ctx.overrides or {}).get("loss", loss_part)
    stream = PromptStream(items, rng, a["data_fraction"])
    dynamic, pad_id = a["dynamic_sampling"], tok.pad_token_id
    history, started = [], datetime.now()

    for step in range(1, a["steps"] + 1):
        if stream.exhausted:
            log(f"drew {stream.drawn} prompts ({stream.drawn / len(items):.0%} of the data): done")
            break
        t0 = datetime.now()
        # rollouts. dynamic_sampling: a group whose responses all scored the same has advantage 0 and teaches nothing, so it
        # is dropped and more prompts are drawn (up to max_chunks lookups of lookup_prompts) until prompts_per_step groups remain
        parts, kept_groups, drawn = [], 0, 0
        all_rewards, all_tokens, all_finished = [], [], []
        for _ in range(a["max_chunks"] if dynamic else 1):
            if kept_groups >= P:
                break
            batch = stream.take(a["lookup_prompts"] if dynamic else P)
            if not batch:
                break
            drawn += len(batch)
            pids, pmask, comp, cmask, finished = generate_group(model, tok, [b["prompt"] for b in batch], a, device)
            responses = tok.batch_decode(comp, skip_special_tokens=True)
            rewards = torch.tensor([float(ctx.reward(batch[i // G], responses[i])) for i in range(len(responses))],
                                   device=device).view(len(batch), G)
            all_rewards.append(rewards.flatten())
            all_tokens.append(cmask.sum(dim=1).float())
            all_finished.append(finished)
            adv = advantages_fn(rewards, a).view(-1)
            spread = rewards.std(dim=1)
            if dynamic:
                keep = []
                for j in range(len(batch)):
                    if spread[j] > 1e-6 and kept_groups < P:      # flat group, or the batch is already full
                        keep.append(j)
                        kept_groups += 1
                if keep:
                    idx = torch.tensor([j * G + g for j in keep for g in range(G)], device=device)
                    parts.append((pids[idx], pmask[idx], comp[idx], cmask[idx], adv[idx]))
            else:
                kept_groups = int((spread > 0).sum())
                if kept_groups:
                    parts.append((pids, pmask, comp, cmask, adv))
        if not all_rewards:
            break
        rec = {"step": step, "reward_mean": torch.cat(all_rewards).mean().item(), "groups_with_signal": kept_groups,
               "completion_tokens": torch.cat(all_tokens).mean().item(),
               "truncated": 1 - torch.cat(all_finished).float().mean().item()}
        if dynamic:
            rec["prompts_drawn"] = drawn
        if not parts:                     # every group scored the same: nothing to learn from
            rec["skipped"] = True
            history.append(rec)
            log(f"step {step}/{a['steps']} | reward {rec['reward_mean']:.3f} | no reward spread, no update")
            continue
        prompt_ids, prompt_mask, comp, comp_mask, adv = merge_parts(parts, pad_id)

        n_rows, n_tokens = comp.shape[0], comp_mask.sum().item()
        model.train()
        slices = list(micro_batches(prompt_ids, prompt_mask, comp, comp_mask, a["micro_batch_size"]))
        ref = old = None
        with torch.no_grad():
            if a["beta"] > 0:
                with model.disable_adapter():
                    ref = [completion_logps(model, *d, a["temperature"]) for _, d in slices]
            if a["num_iterations"] > 1:
                old = [completion_logps(model, *d, a["temperature"]) for _, d in slices]
        for _ in range(a["num_iterations"]):
            loss_value = kl_sum = clip_sum = tok_sum = 0.0
            for k, (sl, d) in enumerate(slices):
                logps = completion_logps(model, *d, a["temperature"])
                part, kl, clipped, toks = loss_fn(logps, logps.detach() if old is None else old[k],
                                                    None if ref is None else ref[k], adv[sl], d[3], a, n_rows, n_tokens)
                scaler.scale(part).backward()
                loss_value += part.item(); kl_sum += kl; clip_sum += clipped; tok_sum += toks
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a["max_grad_norm"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
        rec.update(loss=loss_value, kl=kl_sum / max(tok_sum, 1), clip_fraction=clip_sum / max(tok_sum, 1),
                   grad_norm=float(gn), seconds=(datetime.now() - t0).total_seconds())
        history.append(rec)
        log(f"step {step}/{a['steps']} | reward {rec['reward_mean']:.3f} | signal {kept_groups}/{P} | "
            f"tokens {rec['completion_tokens']:.0f} | kl {rec['kl']:.4f} | {rec['seconds']:.1f}s")
    seconds = (datetime.now() - started).total_seconds()
    save_merged(model, tok, ctx.out_dir, ctx.model_path)
    return {"prompts": len(items), "train_seconds": seconds, "history": history}
