# LEAN-RL

**Lab for Efficient Alignment of Networks via Reinforcement Learning**

LEAN-RL is a research repo for studying how to align language models efficiently with reinforcement learning. It holds small, reproducible post-training experiments (fine-tuning, RL with verifiable rewards, benchmarking) that run on modest hardware, such as a free Colab T4 or a laptop.

Each experiment is self-contained: its models, data, training scripts, results and benchmarks are tracked together, so runs are easy to compare and repeat.

## Repository layout

```
training_methods/   training scripts (train_lora.py, train_grpo.py)
eval/               benchmark scorers and evaluation.py
dataset/            local datasets
model_checkpoints/  base and fine-tuned checkpoints (weights are git-ignored)
inference_results/  model responses as JSONL shards, one folder per checkpoint
benchmarks/         benchmark reports and per-prompt results
batch_inference.py, batch_inference_vllm.py   greedy inference (local / vLLM on CUDA)
colab_inference.ipynb   the full pipeline on a Colab T4
load_model.py, load_dataset.py, paths.py      downloads and path constants
```

## Installation

```bash
pip install -r requirements.txt
pip install vllm   # optional, CUDA GPUs only, for batch_inference_vllm.py
python load_model.py   # downloads Qwen/Qwen2.5-1.5B to model_checkpoints/qwen_1.5b_pretrained
```

## Experiments

### Experiment 1: LoRA and GRPO on a small open-source model with IFEval

A first end-to-end run on a small open-source model: [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) is fine-tuned with LoRA, then trained further with GRPO, and measured on [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval).

**Setup**

- **Pipeline:** pretrained model → LoRA supervised fine-tuning → GRPO → benchmark.
- **Training data:** [HuggingFaceH4/ifeval-like-data](https://huggingface.co/datasets/HuggingFaceH4/ifeval-like-data), for both LoRA and the GRPO prompts.
- **Reward:** Google's official IFEval checker, scoring the share of a prompt's instructions that a response follows.
- **Benchmark:** the 541 IFEval prompts, scored strict and loose, with three metrics: prompt-level accuracy, instruction-level accuracy and compositional decay.
- **Hardware:** a single free Colab T4 (float16).
- **Run settings:** LoRA 2 epochs (rank 16, lr 1e-4, examples up to 2048 tokens); GRPO 50 steps × 4 prompts × 8 samples, lr 1e-5, β = 0.04, up to 2048 new tokens.

**Results**

Qwen2.5-1.5B on IFEval (541 prompts, greedy decoding, max 2048 new tokens), strict / loose, in %.

| Model | Prompt-level | Instruction-level | Compositional decay (strict): 1 / 2 / 3 kinds |
|---|---|---|---|
| Pretrained | 22.0 / 24.0 | 31.9 / 33.8 | 32.7 / 9.3 / 0.0 |
| + LoRA SFT | 39.2 / 43.3 | 50.6 / 54.9 | 52.6 / 23.1 / 12.8 |
| + GRPO (50 steps) | 39.2 / 43.6 | 50.2 / 54.4 | 53.2 / 23.1 / 8.5 |

**Takeaway:** LoRA SFT gives a large gain over the pretrained model. GRPO after 50 steps shows no measurable gain over LoRA. A paired comparison finds 18 prompts won by each model (strict, McNemar p = 1.0), and the 95% CI on the prompt-level difference is ±2.2 points. The GRPO policy barely moved from the LoRA model (KL ≈ 0.001–0.003), so longer runs are the next thing to try. Reports are in `benchmarks/`.

**Metrics**

1. **Prompt-level accuracy:** prompts whose instructions are all followed, out of all prompts.
2. **Instruction-level accuracy:** instructions followed, out of all instructions (also reported per instruction id).
3. **Compositional decay:** strict prompt accuracy against the number of different instruction kinds in the prompt.

Each is reported strict and loose (loose retries after stripping common response artifacts).

**Reproduce**

1. **Inference** (output goes to `inference_results/<model>/`):

   ```bash
   python batch_inference.py \
     --model_path model_checkpoints/qwen_1.5b_pretrained \
     --dataset_path dataset/ifeval/ifeval_input_data.jsonl
   ```

2. **LoRA fine-tuning:**

   ```bash
   python training_methods/train_lora.py --max_len 2048
   ```

3. **GRPO** from the LoRA checkpoint:

   ```bash
   python training_methods/train_grpo.py \
     --model_path model_checkpoints/qwen_1.5b_ft_0001 \
     --steps 50 --max_new_tokens 2048
   ```

   Each step samples `--group_size` responses per prompt, scores them with the IFEval checker, and nudges the model toward responses that beat their group's average, with a KL penalty to the starting model. Use `--steps 2 --prompts_per_step 2 --group_size 4` for a smoke test.

4. **Evaluate** one folder per checkpoint:

   ```bash
   python eval/evaluation.py --results_dir inference_results/qwen_1.5b_grpo
   ```

   This writes `benchmarks/benchmark_<checkpoint>_<timestamp>.json` plus the per-prompt strict and loose results.

5. **Colab (T4):** open `colab_inference.ipynb`, select a T4 runtime and run the cells in order. Session storage is cleared when the session ends, so download the checkpoint zips and `inference_results.zip` right after the last cell.

## Citation

```bibtex
@article{dai2025stable,
  title={Stable Reinforcement Learning for Efficient Reasoning},
  author={Muzhi Dai and Shixuan Liu and Qingyi Si},
  journal={arXiv preprint arXiv:2505.18086},
  year={2025}
}
```

## Acknowledgements

Built on [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-1.5B), [PEFT](https://github.com/huggingface/peft), [vLLM](https://github.com/vllm-project/vllm), the official [IFEval](https://arxiv.org/abs/2311.07911) scorer and [HuggingFaceH4/ifeval-like-data](https://huggingface.co/datasets/HuggingFaceH4/ifeval-like-data). The README structure follows [TRL](https://github.com/huggingface/trl) and [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF).
