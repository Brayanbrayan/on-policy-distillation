"""Where does the per-token student-teacher KL estimate sit? Buckets by token type and by position in the answer.
Colab:
  %run scripts/kl_breakdown.py --tag s0 --ckpt untrained:none --ckpt distilled:/content/drive/MyDrive/opd-runs/opd_s0_v2/lora_step230.npz --ckpt sft:/content/drive/MyDrive/opd-runs/sft_v2/lora_step232.npz
The first --ckpt is the reference. Does not touch git."""
import argparse, json, os, time
from src.models import make_mesh, hbm, load, STUDENT_ID, TEACHER_ID   # imports src.env_setup first
from src.lora import apply_lora
from src import eval_gsm8k as ev
from src import opd
import numpy as np, jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flax import nnx
from transformers import AutoTokenizer
from tunix.generate import sampler as sampler_lib, tokenizer_adapter
from tunix.rl import common

CATS = ["final answer (boxed)", "numbers in reasoning", "words", "punctuation and markup", "stop token"]
POS = [(0, 8, "tokens 0-7"), (8, 32, "tokens 8-31"), (32, 128, "tokens 32-127"), (128, 10**9, "tokens 128+")]


def categorize(ids, hf_tok, im_end):
    pieces = hf_tok.batch_decode([[int(t)] for t in ids], clean_up_tokenization_spaces=False)
    pieces = ["" if int(t) == im_end else p for t, p in zip(ids, pieces)]
    text = "".join(pieces); offs = np.cumsum([0] + [len(p) for p in pieces])
    span = None; s = text.rfind("\\boxed{")
    if s >= 0:
        i = j = s + len("\\boxed{"); depth = 1
        while j < len(text) and depth:
            depth += (text[j] == "{") - (text[j] == "}"); j += 1
        if depth == 0: span = (i, j - 1)          # characters of the content inside the braces
    out = []
    for k, (t, p) in enumerate(zip(ids, pieces)):
        if int(t) == im_end: out.append("stop token")
        elif span and offs[k] < span[1] and offs[k + 1] > span[0]: out.append("final answer (boxed)")
        elif any(ch.isdigit() for ch in p): out.append("numbers in reasoning")
        elif any(ch.isalpha() for ch in p): out.append("words")
        else: out.append("punctuation and markup")
    return out


def analyse(comp, mask, delta, hf_tok, im_end):
    n = comp.shape[0]
    A = {"mass": {k: np.zeros(n) for k in CATS + [p[2] for p in POS]}, "tok": {k: np.zeros(n) for k in CATS + [p[2] for p in POS]}}
    for b in range(n):
        m = mask[b] > 0; ids = comp[b][m]; d = delta[b][m]
        for k, (cname, dv) in enumerate(zip(categorize(ids, hf_tok, im_end), d)):
            A["mass"][cname][b] += dv; A["tok"][cname][b] += 1
            for lo, hi, nm in POS:
                if lo <= k < hi:
                    A["mass"][nm][b] += dv; A["tok"][nm][b] += 1; break
    return A


def mean_se(x): return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def show(label, A, keys, n):
    tot_m = sum(A["mass"][k].sum() for k in keys); tot_t = sum(A["tok"][k].sum() for k in keys)
    print(f"  {'':26s} {'tokens':>8s} {'KL/token':>9s} {'nats/answer':>12s} {'share of KL':>12s}")
    for k in keys:
        t, m = A["tok"][k].sum(), A["mass"][k].sum()
        print(f"  {k:26s} {100 * t / tot_t:7.1f}% {m / max(t, 1):9.3f} {m / n:12.2f} {100 * m / tot_m:11.1f}%")


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True); p.add_argument("--ckpt", action="append", required=True, help="label:path (path 'none' = untrained)")
    p.add_argument("--n", type=int, default=256); p.add_argument("--bs", type=int, default=16)
    p.add_argument("--max-new", type=int, default=384); p.add_argument("--max-prompt", type=int, default=256)
    return p.parse_args(argv)


def main(a):
    from google.colab import drive; drive.mount("/content/drive")
    outdir = f"/content/drive/MyDrive/opd-runs/kl_breakdown_{a.tag}"; os.makedirs(outdir, exist_ok=True)
    os.makedirs("results/analysis", exist_ok=True); os.makedirs("results/figures", exist_ok=True)
    assert a.n % a.bs == 0 and a.bs % 4 == 0
    hf_tok = AutoTokenizer.from_pretrained(STUDENT_ID); tok = tokenizer_adapter.TokenizerAdapter(hf_tok)
    PAD = hf_tok.convert_tokens_to_ids("<|endoftext|>"); IM_END = hf_tok.convert_tokens_to_ids("<|im_end|>"); eos = [IM_END, PAD]
    mesh = make_mesh()
    student = apply_lora(load(STUDENT_ID, mesh), mesh, seed=0)
    teacher = load(TEACHER_ID, mesh); hbm("student + teacher")
    _, template, _ = nnx.split(student, nnx.LoRAParam, ...)
    c = student.config
    smp = sampler_lib.Sampler(transformer=student, tokenizer=tok, cache_config=sampler_lib.CacheConfig(
        cache_size=a.max_prompt + a.max_new, num_layers=c.num_layers, num_kv_heads=c.num_kv_heads, head_dim=c.head_dim))
    t_gd, t_st = nnx.split(teacher)
    prompts = [ev.make_prompt(hf_tok, q) for q, _ in ev.load_gsm8k_test(a.n)]

    allA, summary = {}, {}
    for spec in a.ckpt:
        label, path = spec.split(":", 1)
        nnx.update(student, template if path == "none" else opd.load_lora(template, path))
        s_gd, s_st = nnx.split(student)
        comps, masks, deltas, t0 = [], [], [], time.time()
        for bi, i in enumerate(range(0, a.n, a.bs)):
            out = smp(input_strings=prompts[i:i + a.bs], max_generation_steps=a.max_new, max_prompt_length=a.max_prompt,
                      temperature=1.0, top_k=None, top_p=1.0, seed=777000 + bi, eos_tokens=eos)
            comp, mask, _ = opd.completion_batch(out.tokens, a.max_new, IM_END, PAD)
            pa, cj = jnp.asarray(np.asarray(out.padded_prompt_tokens)), jnp.asarray(comp)
            for k in range(0, a.bs, 4):
                sl = slice(k, k + 4)
                t_lp = common.compute_per_token_logps(t_gd, t_st, pa[sl], cj[sl], pad_id=PAD, eos_id=IM_END)
                s_lp = common.compute_per_token_logps(s_gd, s_st, pa[sl], cj[sl], pad_id=PAD, eos_id=IM_END)
                deltas.append(np.asarray(s_lp - t_lp))
            comps.append(comp); masks.append(mask)
        comp, mask, delta = np.concatenate(comps), np.concatenate(masks), np.concatenate(deltas)
        np.savez_compressed(f"{outdir}/{label}.npz", comp=comp.astype(np.int32), mask=mask.astype(np.uint8), delta=delta.astype(np.float32))
        A = analyse(comp, mask, delta, hf_tok, IM_END); allA[label] = A
        n, ntok = comp.shape[0], float(mask.sum())
        print(f"\n=== {label}: {n} answers, mean length {ntok / n:.0f} tokens, mean per-token KL estimate {float((delta * mask).sum() / ntok):.3f} ({time.time() - t0:.0f}s)")
        print(" by token type"); show(label, A, CATS, n)
        print(" by position in the answer"); show(label, A, [p[2] for p in POS], n)
        summary[label] = {"n_answers": n, "mean_len": ntok / n, "mean_kl_per_token": float((delta * mask).sum() / ntok),
                          "by_type": {k: {"token_share": float(A["tok"][k].sum() / ntok), "kl_per_token": float(A["mass"][k].sum() / max(A["tok"][k].sum(), 1)),
                                          "nats_per_answer": mean_se(A["mass"][k])} for k in CATS},
                          "by_position": {p[2]: {"token_share": float(A["tok"][p[2]].sum() / ntok), "kl_per_token": float(A["mass"][p[2]].sum() / max(A["tok"][p[2]].sum(), 1)),
                                                 "nats_per_answer": mean_se(A["mass"][p[2]])} for p in POS}}

    ref = a.ckpt[0].split(":", 1)[0]
    for spec in a.ckpt[1:]:
        label = spec.split(":", 1)[0]
        for title, keys in (("type", CATS), ("position", [p[2] for p in POS])):
            red = {}
            for k in keys:
                m0, s0 = mean_se(allA[ref]["mass"][k]); m1, s1 = mean_se(allA[label]["mass"][k])
                red[k] = (m0 - m1, 1.96 * float(np.hypot(s0, s1)))
            tot = sum(v[0] for v in red.values())
            print(f"\n=== drop in KL per answer, {ref} minus {label}, by {title} (total {tot:.1f} nats)")
            for k in keys:
                tokshare = allA[ref]["tok"][k].sum() / sum(allA[ref]["tok"][x].sum() for x in keys)
                print(f"  {k:26s} {red[k][0]:7.2f} +/- {red[k][1]:.2f} nats   share of drop {100 * red[k][0] / tot:6.1f}%   (share of {ref} tokens {100 * tokshare:.1f}%)")
            summary.setdefault("drop_vs_" + ref, {}).setdefault(label, {})[title] = {k: {"nats": v[0], "ci95": v[1], "share": v[0] / tot} for k, v in red.items()}

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, keys, ttl in ((axs[0], CATS, "by token type"), (axs[1], [p[2] for p in POS], "by position in the answer")):
        w = 0.8 / len(a.ckpt)
        for j, spec in enumerate(a.ckpt):
            lab = spec.split(":", 1)[0]; ms = [mean_se(allA[lab]["mass"][k]) for k in keys]
            ax.bar(np.arange(len(keys)) + j * w, [m for m, _ in ms], w, yerr=[1.96 * s for _, s in ms], capsize=2, label=lab)
        ax.set_xticks(np.arange(len(keys)) + 0.4 - w / 2); ax.set_xticklabels(keys, rotation=20, ha="right")
        ax.set_ylabel("KL estimate per answer (nats)"); ax.set_title(ttl); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"results/figures/kl_breakdown_{a.tag}.png", dpi=200)
    json.dump(summary, open(f"results/analysis/kl_breakdown_{a.tag}.json", "w"), indent=2)
    print(f"\nwrote results/analysis/kl_breakdown_{a.tag}.json and results/figures/kl_breakdown_{a.tag}.png; per-token arrays are in {outdir}")


if __name__ == "__main__":
    main(parse())
