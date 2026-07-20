"""Quality, latency, and cost metrics.

Targets from Zhang et al. (CHI 2025):
    text -> gloss           BLEU-4 = 0.276
    non-manual detection    precision = 0.91, recall = 0.97

Their numbers were computed on their ASLLRP-derived split with their preprocessing.
Ours will NOT be directly comparable unless we replicate both. Report that plainly.
And remember: BLEU on ASLG-PC12 rewards matching RULE-GENERATED glosses, which is not
the same as ASL quality. This is why the error analysis exists.
"""
from __future__ import annotations

import statistics

import sacrebleu
from sklearn.metrics import precision_recall_fscore_support

from ..config import NMM_LABELS


def corpus_bleu(hypotheses: list[str], references: list[str]) -> float:
    """Corpus BLEU-4 (sacrebleu), rescaled to 0–1 to match the paper's 0.276 target.

    Uses `tokenize="none"`: our gloss is already whitespace-tokenized and we want EXACT token
    matching, so hyphenated tokens (`X-I`, `DESC-IMPORTANT`, `fs-WORD`) and punctuation stay whole
    instead of being re-split by sacrebleu's default `13a` tokenizer (which would inflate/deflate
    the score on notation alone). See docs/gloss_conventions.md.
    """
    return sacrebleu.corpus_bleu(hypotheses, [references], tokenize="none").score / 100.0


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
