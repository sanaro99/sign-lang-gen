"""One-off scoring pass for the confirmatory pre-registration (docs/confirmatory_preregistration.md).
Not a permanent script -- ad hoc, to get real numbers into paper/main.tex before the meeting.
"""
import json
import statistics
import sys

import sacrebleu

sys.path.insert(0, "src")
from aslgloss.data.loaders import load_example_pool
from aslgloss.evaluation.sign_selection import copy_floor, sign_selection_f1

RUNS = {
    "baseline": "results/asllrp_strat_baseline_20260810T210813Z",
    "multiprompt": "results/asllrp_strat_multiprompt_20260811T011508Z",
    "context": "results/asllrp_strat_context_20260811T014447Z",
    "rag": "results/asllrp_strat_rag_20260811T035247Z",
    "context_rag": "results/asllrp_strat_context_rag_20260811T053034Z",
}


def load(run_dir):
    with open(f"{run_dir}/predictions.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def bleu_both(hyps, refs):
    none_ = sacrebleu.corpus_bleu(hyps, [refs], tokenize="none")
    a13 = sacrebleu.corpus_bleu(hyps, [refs], tokenize="13a")
    return none_.score / 100.0, a13.score / 100.0


def chrf(hyps, refs):
    return sacrebleu.corpus_chrf(hyps, [refs]).score / 100.0


def paired_bootstrap_bleu(hyps_a, hyps_b, refs, n_samples=1000, seed=7):
    import random
    n = len(refs)
    delta_obs = (sacrebleu.corpus_bleu(hyps_b, [refs], tokenize="none").score
                 - sacrebleu.corpus_bleu(hyps_a, [refs], tokenize="none").score) / 100.0
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_samples):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = [hyps_a[i] for i in idx]
        sb = [hyps_b[i] for i in idx]
        sr = [refs[i] for i in idx]
        deltas.append((sacrebleu.corpus_bleu(sb, [sr], tokenize="none").score
                        - sacrebleu.corpus_bleu(sa, [sr], tokenize="none").score) / 100.0)
    deltas.sort()
    lo, hi = deltas[int(0.025 * n_samples)], deltas[min(int(0.975 * n_samples), n_samples - 1)]
    p = 2 * sum(d <= 0 for d in deltas) / n_samples if delta_obs >= 0 else 2 * sum(d >= 0 for d in deltas) / n_samples
    return {"delta": delta_obs, "ci_low": lo, "ci_high": hi, "p_value": min(p, 1.0)}


def paired_ttest_signf1(hyps_a, hyps_b, refs):
    from scipy import stats
    fa = sign_selection_f1(hyps_a, refs)["per_sentence_f1"]
    fb = sign_selection_f1(hyps_b, refs)["per_sentence_f1"]
    diffs = [b - a for a, b in zip(fa, fb)]
    mean_d = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    t, p = stats.ttest_rel(fb, fa)
    n = len(diffs)
    se = sd / (n ** 0.5)
    tcrit = stats.t.ppf(0.975, df=n - 1)
    return {"delta": mean_d, "ci_low": mean_d - tcrit * se, "ci_high": mean_d + tcrit * se,
            "t": float(t), "p_value": float(p), "n": n}


# --- floor ---
test = load_example_pool("data/processed/asllrp_strat/test.jsonl")
pool = load_example_pool("data/processed/asllrp_strat/example_pool.jsonl")
floor = copy_floor([e.text for e in test], [e.gloss for e in test],
                    [e.text for e in pool], [e.gloss for e in pool])
floor_bleu_none, floor_bleu_13a = bleu_both(floor["hypotheses"], [e.gloss for e in test])
floor_chrf = chrf(floor["hypotheses"], [e.gloss for e in test])
print(f"COPY-BASELINE FLOOR (n={floor['n']}): sign-F1={floor['sign_f1']:.4f}  "
      f"BLEU-4(none)={floor_bleu_none:.4f}  BLEU-4(13a)={floor_bleu_13a:.4f}  chrF={floor_chrf:.4f}")
print()

# --- each condition ---
results = {}
for name, d in RUNS.items():
    rows = load(d)
    hyps = [r["hypothesis"] for r in rows]
    refs = [r["reference"] for r in rows]
    sf1 = sign_selection_f1(hyps, refs)
    b_none, b_13a = bleu_both(hyps, refs)
    c = chrf(hyps, refs)
    results[name] = {"hyps": hyps, "refs": refs, "sign_f1": sf1["f1"],
                      "sign_p": sf1["precision"], "sign_r": sf1["recall"],
                      "bleu_none": b_none, "bleu_13a": b_13a, "chrf": c,
                      "avg_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in rows),
                      "avg_latency": statistics.mean(r["latency_s"] for r in rows)}
    print(f"{name:>12} (n={len(rows)}): sign-F1={sf1['f1']:.4f} (P={sf1['precision']:.4f} R={sf1['recall']:.4f})  "
          f"BLEU-4(none)={b_none:.4f}  BLEU-4(13a)={b_13a:.4f}  chrF={c:.4f}  "
          f"avg_tokens={results[name]['avg_prompt_tokens']:.0f}  avg_latency={results[name]['avg_latency']:.2f}s")

print()
print("=== vs copy-baseline floor (sign-F1) ===")
for name, r in results.items():
    print(f"  {name}: {r['sign_f1']:.4f} vs floor {floor['sign_f1']:.4f} -> {r['sign_f1'] - floor['sign_f1']:+.4f}")

print()
print("=== vs copy-baseline floor (BLEU-4 none) ===")
for name, r in results.items():
    print(f"  {name}: {r['bleu_none']:.4f} vs floor {floor_bleu_none:.4f} -> {r['bleu_none'] - floor_bleu_none:+.4f}")

print()
print("=== paired significance: baseline vs each condition (full pre-registered family) ===")
pairs = [("baseline", "multiprompt"), ("baseline", "context"), ("baseline", "rag"), ("baseline", "context_rag")]
sign_ps = []
bleu_ps = []
rows_out = []
for a, b in pairs:
    ra, rb = results[a], results[b]
    bb = paired_bootstrap_bleu(ra["hyps"], rb["hyps"], ra["refs"])
    tt = paired_ttest_signf1(ra["hyps"], rb["hyps"], ra["refs"])
    rows_out.append((a, b, bb, tt))
    bleu_ps.append(bb["p_value"])
    sign_ps.append(tt["p_value"])


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        val = min((m - rank) * pvals[i], 1.0)
        running_max = max(running_max, val)
        adj[i] = running_max
    return adj


bleu_holm = holm(bleu_ps)
sign_holm = holm(sign_ps)

for (a, b, bb, tt), bh, sh in zip(rows_out, bleu_holm, sign_holm):
    print(f"  {a} -> {b}:")
    print(f"    BLEU-4(none) paired bootstrap: delta={bb['delta']:+.4f}  CI=[{bb['ci_low']:+.4f},{bb['ci_high']:+.4f}]  p={bb['p_value']:.4f}  Holm-p={bh:.4f}")
    print(f"    sign-F1 paired t-test:         delta={tt['delta']:+.4f}  CI=[{tt['ci_low']:+.4f},{tt['ci_high']:+.4f}]  t={tt['t']:+.3f}  p={tt['p_value']:.4f}  Holm-p={sh:.4f}")
