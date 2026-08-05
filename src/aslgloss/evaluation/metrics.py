"""Quality, latency, and cost metrics.

Targets from Zhang et al. (CHI 2025):
    text -> gloss           BLEU-4 = 0.276
    non-manual detection    precision = 0.91, recall = 0.97

Their numbers were computed on their ASLLRP-derived split with their preprocessing.
Ours will NOT be directly comparable unless we replicate both. Report that plainly.
And remember: BLEU on ASLG-PC12 rewards matching RULE-GENERATED glosses, which is not
the same as ASL quality. This is why the error analysis exists.

Measurement-stack additions (2026-07-18, gap G2 of the architecture map):
  - `normalize_real_asl` — a deliberately lossy "reachable-token" transform for real-ASL
    references (ASLLRP/NCSLGR), whose articulatory/spatial notation is un-generatable from
    English text and pins raw BLEU at a ~0.04 floor (see docs/results_report_asllrp.md §3).
  - `corpus_chrf`, `bleu_components` — chrF and per-n-gram precisions / brevity penalty,
    which discriminate where BLEU-4 floors out.
  - `paired_bootstrap_bleu` — paired bootstrap significance for condition-vs-baseline
    deltas, so no comparison table ships without error bars again.
  - `exact_match`, `rouge_l` — the metrics README promised but were never wired.

`summarize_run` (dead code that read a non-existent `GlossResult.reference`) was removed;
`scripts/evaluate.py` is the single aggregation path.
"""
from __future__ import annotations

import random
import statistics
from collections import Counter

import sacrebleu
from sklearn.metrics import precision_recall_fscore_support

from ..config import NMM_LABELS
# Token categories come from aslgloss.notation (single canonical definition — they had
# drifted across eight files). This module's transform runs OPPOSITE to
# data/asllrp_clean.py's: that one expands notation for data prep, this collapses it
# for scoring. Sharing the category definitions is right; merging the transforms is not.
from ..notation import HAND_PREFIX as _HAND_PREFIX_RE
from ..notation import lexical_core
from ..notation import LOCUS_SUFFIX as _LOCUS_SUFFIX_RE
from ..notation import is_classifier as _is_classifier


def corpus_bleu(hypotheses: list[str], references: list[str]) -> float:
    """Corpus BLEU-4 (sacrebleu), rescaled to 0–1 to match the paper's 0.276 target.

    Uses `tokenize="none"`: our gloss is already whitespace-tokenized and we want EXACT token
    matching, so hyphenated tokens (`X-I`, `DESC-IMPORTANT`, `fs-WORD`) and punctuation stay whole
    instead of being re-split by sacrebleu's default `13a` tokenizer (which would inflate/deflate
    the score on notation alone). See docs/gloss_conventions.md.
    """
    return sacrebleu.corpus_bleu(hypotheses, [references], tokenize="none").score / 100.0


def bleu_components(hypotheses: list[str], references: list[str]) -> dict:
    """BLEU-4 with its parts: per-n-gram precisions (%) and the brevity penalty.

    docs/results_report_asllrp.md showed the 37 -> 11 -> 3 -> 1 precision cliff is the most
    informative shape when BLEU-4 sits at its floor — so report the parts, not just the product.
    """
    b = sacrebleu.corpus_bleu(hypotheses, [references], tokenize="none")
    return {
        "bleu4": b.score / 100.0,
        "p1": b.precisions[0],
        "p2": b.precisions[1],
        "p3": b.precisions[2],
        "p4": b.precisions[3],
        "brevity_penalty": b.bp,
    }


def corpus_chrf(hypotheses: list[str], references: list[str]) -> float:
    """Corpus chrF (sacrebleu, default chrF2), rescaled to 0–1.

    Character n-grams give partial credit inside tokens (IX-3p vs IX-3p:i, fs-GALLAUDET vs
    ns-GALLAUDET), so chrF discriminates between conditions in exactly the regime where
    exact-token BLEU-4 floors out on notation. Metric-hygiene item from the landscape review §4.
    """
    return sacrebleu.corpus_chrf(hypotheses, [references]).score / 100.0


def exact_match(hypotheses: list[str], references: list[str]) -> float:
    """Fraction of sentences whose whitespace-normalized gloss equals the reference exactly."""
    if not hypotheses:
        return 0.0
    same = sum(" ".join(h.split()) == " ".join(r.split())
               for h, r in zip(hypotheses, references))
    return same / len(hypotheses)


def _lcs_len(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence of two token lists."""
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b):
            curr.append(prev[j] + 1 if x == y else max(curr[j], prev[j + 1]))
        prev = curr
    return prev[-1]


def rouge_l(hypotheses: list[str], references: list[str]) -> float:
    """Mean sentence-level ROUGE-L F1 over whole gloss tokens (0–1).

    Implemented directly rather than via `rouge_score`: that package's default tokenizer splits
    `fs-WORD` / `IX-3p` on the hyphen, which is exactly wrong for gloss, and the whole-token
    behaviour we do want is a plain LCS. Keeping it in-house also keeps the dependency out
    (see docs/decision_log.md 2026-07-19).
    """
    if not hypotheses:
        return 0.0
    scores = []
    for h, r in zip(hypotheses, references):
        ht, rt = h.split(), r.split()
        lcs = _lcs_len(ht, rt)
        if not lcs:
            scores.append(0.0)
            continue
        p, rec = lcs / len(ht), lcs / len(rt)
        scores.append(2 * p * rec / (p + rec))
    return statistics.mean(scores)


# ---------------------------------------------------------------------------
# Reachable-token normalization for real-ASL (ASLLRP/NCSLGR) references — G2.
# ---------------------------------------------------------------------------



def normalize_real_asl(gloss: str) -> str:
    """Collapse a real-ASL gloss string to the tokens *reachable from English text alone*.

    ASLLRP-family references encode articulatory/spatial/prosodic detail that no text-only model
    can produce (docs/results_report_asllrp.md §3): spatial loci (`IX-3p:i`, `SELF-3p:j`),
    handedness (`(2h)`), prosody/gesture (`5"pause"`), classifiers (`DCL:B"curved"`). Scoring raw
    against these pins BLEU-4 at its noise floor and makes every condition indistinguishable.

    This transform is applied to BOTH hypothesis and reference to yield a SECONDARY
    "reachable-token" score. Rules (each mirrors or extends the paper's own Step-2 cleaning):
      - drop classifier tokens (DCL/LCL/SCL/BCL/ICL/BPCL/PCL...) — paper drops them too
      - drop tokens containing quoted material (gesture/prosody: `5"pause"`, `"what"`)
      - strip handedness prefixes `(2h)`/`(1h)`/`(alt.)` — paper drops these markers
      - strip spatial locus suffixes `:i`, `:j`, `:i/j` (keep the sign, drop the locus)
      - unify name/loan/fingerspelling prefixes: `ns-X`, `#X`, `fs-X-Y-Z`, and any combination
        of these (`ns-fs-X`, `ns-#X`, ...) -> a single `fs-XYZ` form, so a correctly chosen name
        counts regardless of which spelling convention -- or stack of conventions -- was used
      - strip trailing `+` (repetition/compound continuation) — paper drops repetition marks

    This is deliberately lossy. Report it ALONGSIDE raw BLEU, never instead of it, and never
    compare normalized numbers to the paper's 0.276 (which is on their own cleaning).
    """
    out = []
    for tok in gloss.split():
        if _is_classifier(tok):
            continue
        if '"' in tok:
            continue
        t = _HAND_PREFIX_RE.sub("", tok)
        t = _LOCUS_SUFFIX_RE.sub("", t)
        t = t.rstrip("+")
        # Strip each naming marker in turn (a token can stack them, e.g. `ns-fs-MAC`, `ns-#RIT`)
        # rather than branching on only the outermost one -- the old elif-chain left inner
        # markers (and a doubled "fs-fs-" prefix) in place, silently under-crediting hypotheses
        # that used a plainer form of a name the reference happened to double-mark.
        named = False
        if t.startswith("ns-"):
            t, named = t[3:], True
        if t.startswith("#"):
            t, named = t.lstrip("#"), True
        if t.startswith("fs-"):
            t, named = t[3:], True
        if named and t:
            t = "fs-" + t.replace("-", "")
        if t:
            out.append(t)
    return " ".join(out)


def sign_f1(hypotheses: list[str], references: list[str]) -> dict:
    """Order-free sign-selection F1 on lexical cores. SECONDARY / EXPLORATORY.

    Asks the question BLEU cannot separate out: **did the system choose the right signs?**,
    independent of whether it spelled them in ASLLRP's citation form. `WHY` and `(25)WHY` are the
    same sign; BLEU scores the pair as a total miss, and `docs/reproduction_gap_analysis.md` §2.4
    measured that reference recall roughly DOUBLES once citation form is stripped from both sides.

    Multiset-based, so a sign required twice must be produced twice. Averaged over sentences,
    which makes this a genuine per-sentence mean — unlike corpus BLEU, so a paired t-test or
    Wilcoxon IS valid on it.

    STATUS: not in the frozen pre-registration (`docs/preregistration.md` §3 names BLEU-4 as the
    primary and lists the permitted secondaries). This was proposed after the freeze, so it is
    reported as exploratory and **may not carry a confirmatory significance claim** — the same
    rule the pre-registration applies to every other secondary metric. Reported because it
    measures something the primary metric structurally cannot, not because BLEU disappointed.
    """
    if not hypotheses:
        return {"sign_f1": 0.0, "sign_precision": 0.0, "sign_recall": 0.0}
    ps, rs, fs = [], [], []
    for h, r in zip(hypotheses, references):
        hc = Counter(c for c in (lexical_core(t) for t in h.split()) if c)
        rc = Counter(c for c in (lexical_core(t) for t in r.split()) if c)
        overlap = sum((hc & rc).values())
        p = overlap / sum(hc.values()) if hc else 0.0
        rec = overlap / sum(rc.values()) if rc else 0.0
        ps.append(p)
        rs.append(rec)
        fs.append(2 * p * rec / (p + rec) if (p + rec) else 0.0)
    return {"sign_f1": statistics.mean(fs),
            "sign_precision": statistics.mean(ps),
            "sign_recall": statistics.mean(rs)}


def order_score(hypotheses: list[str], references: list[str]) -> float:
    """How well are the CORRECTLY-CHOSEN signs sequenced? SECONDARY / EXPLORATORY.

    Longest common subsequence over lexical cores, normalised by the number of signs actually
    matched — so a system that picks few signs but orders them correctly scores high here, and
    lexical selection (`sign_f1`) is measured separately. Splitting the two matters: the gap
    decomposition found ordering worth <=0.024 BLEU-4, i.e. almost all the loss is selection, and
    a single blended number hides that.

    Same status caveat as `sign_f1`: exploratory, no confirmatory claim.
    """
    if not hypotheses:
        return 0.0
    scores = []
    for h, r in zip(hypotheses, references):
        hc = [c for c in (lexical_core(t) for t in h.split()) if c]
        rc = [c for c in (lexical_core(t) for t in r.split()) if c]
        matched = sum((Counter(hc) & Counter(rc)).values())
        scores.append(_lcs_len(hc, rc) / matched if matched else 0.0)
    return statistics.mean(scores)


def paired_significance(hyps_a: list[str], hyps_b: list[str], references: list[str],
                        n_samples: int = 10000) -> dict:
    """Pre-registered significance test for a BLEU-4 delta: PAR for the p-value, bootstrap for
    the interval.

    `docs/preregistration.md` §5 names **paired approximate randomization** (Riezler & Maxwell
    2005) as the test, because it is less anti-conservative than the bootstrap. That comes from
    `sacrebleu.significance.PairedTest` — a peer-reviewed implementation, preferred over
    anything hand-rolled here.

    The bootstrap below is NOT redundant and was not deleted. sacrebleu's interval is on a
    system's own score; what a comparison table needs is an interval on the DELTA between two
    systems, which sacrebleu does not expose. So: p-value from sacrebleu, delta interval from
    `paired_bootstrap_bleu`. Returns both, plus the sacrebleu signature string, which pins the
    tokenizer and sample count into the record.
    """
    import sacrebleu as _sb
    from sacrebleu.significance import PairedTest

    boot = paired_bootstrap_bleu(hyps_a, hyps_b, references)
    if boot["n"] == 0:
        return {**boot, "p_value_ar": 1.0, "signature": ""}

    res = PairedTest([("baseline", hyps_a), ("system", hyps_b)],
                     {"BLEU": _sb.BLEU(tokenize="none")},
                     references=[references], test_type="ar", n_samples=n_samples)()
    p_ar = res[1]["BLEU"][1].p_value
    return {
        **boot,
        # The bootstrap p-value stays in `p_value` for continuity; the pre-registered one is this.
        "p_value_ar": float(p_ar) if p_ar is not None else 1.0,
        "signature": str(res[0]["BLEU"]),
    }


def paired_bootstrap_bleu(hyps_a: list[str], hyps_b: list[str], references: list[str],
                          n_samples: int = 1000, seed: int = 7) -> dict:
    """Paired bootstrap resampling for the BLEU-4 delta between two systems (Koehn 2004).

    Systems A and B must be scored on the SAME sentences in the same order (paired design).
    Returns the observed delta (B - A), a 95% CI on the delta, and a two-sided p-value
    (the probability that the sign of the delta flips under resampling).

    Every condition-vs-baseline comparison must ship with this — a delta without an
    interval is how the n=50 "RAG dominates" artifact happened.
    """
    assert len(hyps_a) == len(hyps_b) == len(references), "paired design requires aligned lists"
    n = len(references)
    if n == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "n": 0}

    delta_obs = corpus_bleu(hyps_b, references) - corpus_bleu(hyps_a, references)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_samples):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = [hyps_a[i] for i in idx]
        sb = [hyps_b[i] for i in idx]
        sr = [references[i] for i in idx]
        deltas.append(corpus_bleu(sb, sr) - corpus_bleu(sa, sr))
    deltas.sort()
    lo = deltas[int(0.025 * n_samples)]
    hi = deltas[min(int(0.975 * n_samples), n_samples - 1)]
    # two-sided p: how often the resampled delta crosses zero against the observed sign
    if delta_obs >= 0:
        p = 2 * sum(d <= 0 for d in deltas) / n_samples
    else:
        p = 2 * sum(d >= 0 for d in deltas) / n_samples
    return {"delta": delta_obs, "ci_low": lo, "ci_high": hi,
            "p_value": min(p, 1.0), "n": n}


def nmm_scores(preds: list[dict], golds: list[dict]) -> dict:
    """Per-label and macro-averaged precision/recall/F1 for the non-manual markers.

    Targets from the paper: precision 0.91, recall 0.97. `preds`/`golds` are dicts keyed by
    NMM_LABELS with boolean values.
    """
    out = {}
    for label in NMM_LABELS:
        y_pred = [int(p.get(label, False)) for p in preds]
        y_true = [int(g.get(label, False)) for g in golds]
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        out[label] = {"precision": p, "recall": r, "f1": f1}
    out["macro"] = {
        m: statistics.mean(out[lab][m] for lab in NMM_LABELS)
        for m in ("precision", "recall", "f1")
    }
    return out
