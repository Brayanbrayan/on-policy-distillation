# On-Policy Distillation on a TPU

Empirical study comparing **on-policy distillation** (student samples, teacher scores every sampled token, per-token advantage `log p_teacher - log p_student` with zero discount) against **Supervised Fine-Tuning (SFT)** on teacher samples and **GRPO** at roughly ~1M tokens each on a single Colab TPU v5e chip (15.75 GiB) using Tunix (`0.1.7`) in JAX / Flax NNX.

- **Write-up:** [Reproducing on-policy distillation on a single TPU chip](https://brayanbrayan.github.io/2026/11/26/on-policy-distillation-tpu.html)
- **Checkpoints & logs:** [Hugging Face Hub (`BrayanNjoroge/qwen3-0.6b-on-policy-distillation-gsm8k`)](https://huggingface.co/BrayanNjoroge/qwen3-0.6b-on-policy-distillation-gsm8k)

## Setup & Results (GSM8K)

- **Models:** `Qwen3-0.6B` student (1.11 GiB) and `Qwen3-1.7B` teacher (3.21 GiB) in `bf16` (non-thinking mode, shared tokenizer, `\boxed{}` prompt)
- **Adapter & optimizer:** LoRA `rank=16`, `alpha=32` across all 7 projections (`q, k, v, o, gate, up, down`; 10.09M trainable params), AdamW with cosine decay to 10% of peak LR (`1e-4` default)
- **Evaluation:** First 1,312 GSM8K test problems, greedy decoding, 640-token cap, paired 95% bootstrap intervals vs. untrained student (teacher evaluated on all 1,319 problems)

| Run | pass@1 | Change vs. Untrained Student (95% CI) | Approx. Compute |
| --- | --- | --- | --- |
| Untrained student (`Qwen3-0.6B`) | 65.5% | n/a | — |
| SFT, all teacher answers (temp 1.0) | 67.8% | +2.3 (-0.1 to +4.8) | ~12 min sampling + ~5 min train (1.00M tokens) |
| SFT, correct teacher answers only | 67.2% | +1.6 (-0.8 to +4.0) | ~4.4 min train (reuses samples) |
| Distillation, `lr=1e-4`, seed 0 | 66.9% | +1.4 (-1.1 to +4.0) | ~24–25 min (1.01M student / 1.02M scored) |
| Distillation, `lr=1e-4`, seed 1 | 68.1% | +2.6 (-0.2 to +5.1) | ~24–25 min |
| Distillation, warm start from SFT | 67.3% | +1.8 (-0.8 to +4.3) | ~24–25 min |
| Distillation, `lr=3e-5` | 65.6% | +0.1 (-2.4 to +2.5) | ~24–25 min |
| GRPO, `lr=3e-5` (completion required) | 68.0% | +2.4 (-0.2 to +5.1) | ~21 min (0.85M tokens) |
| GRPO, `lr=1e-4` (completion required) | 36.9% | -28.7 (-31.3 to -25.9) | ~19 min (0.68M tokens) |
| Teacher (`Qwen3-1.7B`) | 82.0% | +16.6 (+13.9 to +19.2) | — |

## Key Takeaways & Debugging Notes

- **Tight cluster, no clean method ranking:** All non-collapsed training runs landed between `65.6%` and `68.1%` with intervals touching zero (and a `1.2`-point gap between two seeds of identical distillation), well behind the `82.0%` teacher.
- **Reverse KL fell without proportional accuracy gains:** Mean per-token reverse KL dropped from ~`0.34` to `0.24` nats/token across seeds (and reached ~`0.21` from an SFT warm start), while SFT matched distillation accuracy for less compute.
- **Silent greedy sampling in Tunix `0.1.7`:** Passing `temperature=1.0` without `top_p=1.0` decoded greedily; setting `top_p=1.0`, varying the seed per step, and adding a startup determinism guard fixed it.
- **TPU memory & evaluation traps:** `batch_size=32` with a `512`-token cache (`16,384` positions) fit and sampled at ~2.6k tok/s (`8.40 GiB` peak), whereas `32,768` positions (`bs=64, cache=512` or `bs=32, cache=1024`) failed decode allocation. Moving from a noisy 192-problem / 384-token-cap check to 1,312 problems / 640-token cap stabilized evaluation.

## Layout

- `src/` — library code (rollouts, teacher scoring, loss, eval)
- `scripts/` — entry points for training (`train_sft.py`, `train_opd.py`, `train_grpo.py`) and evaluation (`eval_ckpt.py`)
- `notebooks/` — thin Colab drivers that clone this repo and call scripts
- `configs/` — per-run configs
- `results/` — run logs (`results/runs/`) and final per-problem evaluation outputs (`results/final/`)
- `docs/` — hardware and setup notes (`docs/setup-notes.md`)
