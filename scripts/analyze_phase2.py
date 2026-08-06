"""Confirmatory analysis for the Phase 2 run, following docs/preregistration.md.

Applies the pre-registered plan and nothing else:
  * primary metric BLEU-4 (sacrebleu, both tokenizations), reported as mean +/- SD over R runs
  * run-level paired t-test on per-seed deltas against the split's own baseline
  * Holm-Bonferroni across the confirmatory family
  * SESOI 0.01: nothing below it is claimed regardless of p
  * TOST for any comparison that fails to reject, so a null can be stated as equivalence
  * every cell reported above its split's 1-NN copy baseline

Secondary metrics (chrF, sign-selection F1, ordering) are printed for description and carry no
confirmatory claim, per preregistration section 3.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import sacrebleu
from scipy import stats

from aslgloss.evaluation.metrics import corpus_chrf, order_score, sign_f1

ROOT = Path(__file__).resolve().parents[1]
SESOI = 0.01
SPLIT_DIR = {"paper": "asllrp_paper", "doc": "asllrp"}


def load_runs():
    runs = defaultdict(dict)
    for m in sorted((ROOT / "results").glob("*/manifest.json")):
        j = json.loads(m.read_text())
        name = j["config"]["name"]
        if not name.startswith(("paper_", "doc_")) or j.get("budget_stopped"):
            continue
        preds = [json.loads(x) for x in (m.parent / "predictions.jsonl").read_text().splitlines() if x.strip()]
        runs[name][j["config"]["llm"]["seed"]] = preds
    return runs


def bleu(preds, tok="none"):
    return sacrebleu.corpus_bleu([p["hypothesis"] for p in preds],
                                 [[p["reference"] for p in preds]], tokenize=tok).score / 100.0


def copy_baseline(split):
    """1-NN copy: no LLM, output = nearest pool sentence's gloss. The floor a system must clear."""
    from sentence_transformers import SentenceTransformer
    d = ROOT / "data/processed" / SPLIT_DIR[split]
    pool = [json.loads(x) for x in (d / "example_pool.jsonl").read_text().splitlines() if x.strip()]
    test = [json.loads(x) for x in (d / "test.jsonl").read_text().splitlines() if x.strip()]
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    P = enc.encode([r["text"] for r in pool], convert_to_numpy=True, normalize_embeddings=True,
                   show_progress_bar=False)
    T = enc.encode([r["text"] for r in test], convert_to_numpy=True, normalize_embeddings=True,
                   show_progress_bar=False)
    nn = (T @ P.T).argmax(axis=1)
    return sacrebleu.corpus_bleu([pool[i]["gloss"] for i in nn],
                                 [[r["gloss"] for r in test]], tokenize="none").score / 100.0


def paired_by_sentence(a_preds, b_preds):
    """Align two runs on the sentences both produced; content-filter skips differ between runs."""
    a = {" ".join(p["source"].split()): p for p in a_preds}
    out_a, out_b = [], []
    for p in b_preds:
        k = " ".join(p["source"].split())
        if k in a:
            out_a.append(a[k])
            out_b.append(p)
    return out_a, out_b


def tost(deltas, bound=SESOI):
    """Two one-sided tests. Rejects when the effect is inside +/- bound, i.e. equivalence."""
    d = np.asarray(deltas, dtype=float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if abs(d.mean()) < bound else 1.0
    p_lo = stats.t.sf((d.mean() - (-bound)) / se, n - 1)
    p_hi = stats.t.cdf((d.mean() - bound) / se, n - 1)
    return max(p_lo, p_hi)


def holm(pairs):
    """Holm-Bonferroni. pairs = [(label, p)]. Returns {label: adjusted p}."""
    ordered = sorted(pairs, key=lambda kv: kv[1])
    m, adj, prev = len(ordered), {}, 0.0
    for i, (label, p) in enumerate(ordered):
        prev = min(1.0, max(prev, (m - i) * p))
        adj[label] = prev
    return adj


def main():
    runs = load_runs()
    copies = {s: copy_baseline(s) for s in ("paper", "doc")}

    raw, tests = {}, []
    for split in ("paper", "doc"):
        base = f"{split}_baseline"
        seeds = sorted(runs[base])
        for cond in sorted(k for k in runs if k.startswith(split + "_")):
            raw[cond] = [bleu(runs[cond][s]) for s in sorted(runs[cond])]
            if cond == base:
                continue
            deltas = []
            for s in seeds:
                a, b = paired_by_sentence(runs[base][s], runs[cond][s])
                deltas.append(bleu(b) - bleu(a))
            t, p = stats.ttest_1samp(deltas, 0.0)
            tests.append({"split": split, "condition": cond, "deltas": deltas,
                          "mean": float(np.mean(deltas)), "sd": float(np.std(deltas, ddof=1)),
                          "t": float(t), "p": float(p)})

    adj = holm([(f"{t['split']}/{t['condition']}", t["p"]) for t in tests])

    print("=" * 100)
    print("PRIMARY METRIC: BLEU-4 (sacrebleu, tokenize=none). R=5 repetitions, seeds 1-5.")
    print("Paired t-test on per-seed deltas vs the SAME split's baseline. Holm across all 6 tests.")
    print(f"SESOI = {SESOI}. Nothing below it is claimed as an improvement regardless of p.")
    print("=" * 100)
    for split in ("paper", "doc"):
        print(f"\n{split.upper()} SPLIT   (1-NN copy baseline = {copies[split]:.4f})")
        print(f"  {'condition':<20}{'BLEU mean':>10}{'SD':>8}{'above copy':>12}"
              f"{'delta':>9}{'p':>9}{'p(Holm)':>9}  verdict")
        print("  " + "-" * 96)
        for cond in sorted(k for k in raw if k.startswith(split + "_")):
            v = raw[cond]
            m, sd = float(np.mean(v)), float(np.std(v, ddof=1))
            ac = m - copies[split]
            row = next((t for t in tests if t["condition"] == cond), None)
            if row is None:
                print(f"  {cond:<20}{m:>10.4f}{sd:>8.4f}{ac:>+12.4f}{'':>9}{'':>9}{'':>9}  (baseline)")
                continue
            a = adj[f"{split}/{cond}"]
            if a < 0.05 and row["mean"] >= SESOI:
                verdict = "SIGNIFICANT, above SESOI"
            elif a < 0.05:
                verdict = f"significant, BELOW SESOI ({row['mean']:+.4f}) - not claimed"
            else:
                verdict = f"not significant; TOST p={tost(row['deltas']):.3f}"
            print(f"  {cond:<20}{m:>10.4f}{sd:>8.4f}{ac:>+12.4f}"
                  f"{row['mean']:>+9.4f}{row['p']:>9.4f}{a:>9.4f}  {verdict}")

    print("\n" + "=" * 100)
    print("SECONDARY / DESCRIPTIVE (no confirmatory claim; preregistration section 3)")
    print("=" * 100)
    print(f"  {'condition':<20}{'BLEU(13a)':>11}{'chrF':>9}{'sign_f1':>9}{'sign_P':>8}"
          f"{'sign_R':>8}{'order':>8}")
    for cond in sorted(raw):
        acc = defaultdict(list)
        for s in sorted(runs[cond]):
            pr = runs[cond][s]
            h = [p["hypothesis"] for p in pr]
            r = [p["reference"] for p in pr]
            acc["b13"].append(bleu(pr, "13a"))
            acc["chrf"].append(corpus_chrf(h, r))
            sf = sign_f1(h, r)
            acc["f1"].append(sf["sign_f1"])
            acc["p"].append(sf["sign_precision"])
            acc["r"].append(sf["sign_recall"])
            acc["o"].append(order_score(h, r))
        print(f"  {cond:<20}{np.mean(acc['b13']):>11.4f}{np.mean(acc['chrf']):>9.4f}"
              f"{np.mean(acc['f1']):>9.4f}{np.mean(acc['p']):>8.4f}"
              f"{np.mean(acc['r']):>8.4f}{np.mean(acc['o']):>8.4f}")


if __name__ == "__main__":
    main()
