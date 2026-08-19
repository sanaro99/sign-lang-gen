"""Score every run and emit the Week 6 results table.

Reported per run: BLEU-4 with its parts (1-gram precision + brevity penalty — they discriminate
where BLEU-4 floors out), chrF, exact-match, ROUGE-L, latency, cost, and error tags. For
real-ASL datasets (ASLLRP-notation: ncslgr/asllrp) a SECONDARY "reachable-token" score pair
(bleu4_norm / chrf_norm) is added, computed after `normalize_real_asl` strips notation that is
un-generatable from English text (spatial loci, handedness, classifiers, prosody). Report it
alongside — never instead of — the raw score, and never against the paper's 0.276.

Condition-vs-baseline deltas ship with a paired bootstrap 95% CI and p-value (Koehn 2004),
computed on the intersection of test sentences shared with the same-dataset baseline run.
A delta without an interval is how the n=50 "RAG dominates" artifact happened.

MERGE SAFETY (2026-07-30): `results/*/` (the raw per-run directories this script scans) are
gitignored — only `--out` (results/summary.csv) is tracked, making it the SOLE durable record of
any run whose raw directory no longer exists locally (a fresh clone, a cleaned workspace, a run
made on a teammate's machine). Scanning only `--results-dir` and overwriting `--out` wholesale —
the old behavior — SILENTLY DESTROYS every historical row whose raw directory is gone (caught
live: it would have dropped the real 220-sample ASLLRP four-condition results down to a single
5-sample smoke row). Default behavior now MERGES: rows for a `condition` present in this scan
replace any same-named row from the existing `--out`; conditions absent from this scan but
present in the existing file are carried forward untouched (mismatched columns fill NaN — old
rows simply predate newer metrics). Pass `--no-merge` for a deliberate clean overwrite.

NMM precision/recall (the paper's second metric: P 0.91 / R 0.97) is reported only when
human-adjudicated gold labels exist at --nmm-gold (produced by scripts/nmm_annotation.py;
see docs/nmm_annotation_rubric.md). Without gold labels the NMM columns are simply absent —
model self-predictions are never scored against themselves.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from aslgloss.config import NMM_LABELS
from aslgloss.evaluation import (
    bleu_components, corpus_chrf, exact_match, load_gold, nmm_scores,
    normalize_real_asl, paired_bootstrap_bleu, rouge_l,
)
from aslgloss.evaluation.sign_selection import copy_floor, sign_selection_f1

# Datasets whose references use real ASLLRP-family notation (vs. ASLG-PC12 pseudo-gloss).
REAL_ASL_DATASETS = {"ncslgr", "asllrp"}


def _nmm_row(preds: list[dict], gold: dict[str, dict]) -> tuple[dict, dict]:
    """Match a run's predictions to gold by sentence text; return (summary cols, per-label scores).

    Only items present in the gold file are scored; `nmm_n` says how many, so a partial
    annotation set can't masquerade as full-test-split coverage.
    """
    matched = [
        (p["nmm"], gold[" ".join(p["source"].split())])
        for p in preds
        # p.get("nmm") is {} when the run skipped NMM (--no-nmm), or absent on older/fixture
        # prediction files; scoring either as all-False would lie, so skip both.
        if p.get("nmm") and " ".join(p["source"].split()) in gold
    ]
    if not matched:
        return {"nmm_n": 0}, {}
    scores = nmm_scores([m[0] for m in matched], [m[1] for m in matched])
    cols = {
        "nmm_n": len(matched),
        "nmm_precision": round(scores["macro"]["precision"], 4),
        "nmm_recall": round(scores["macro"]["recall"], 4),
        "nmm_f1": round(scores["macro"]["f1"], 4),
    }
    return cols, scores


def _floor_cols(rows: list[dict], skip: bool = False) -> None:
    """Attach the 1-NN copy floor for each row's OWN split, plus the margin above it.

    A gloss score alone is uninterpretable here. The same system scores very differently depending
    on how the split was built -- measured copy floors on this project's splits run 0.5117
    (paper's random 80/20, inflated by near-duplicate leakage) down to 0.3240 (document holdout).
    Several configurations in this project's history looked publishable and sat BELOW the floor
    for their split; nobody noticed because no floor was reported next to them. So the floor is a
    column, computed from each row's own `data_dir`, not a thing someone remembers to check.

    Cached per split: the floor depends only on the split, not the condition, so N conditions on
    one split embed the pool once. `--no-floor` skips it (embedding needs the sentence-transformers
    model, which a metrics-only rerun may not want to load).
    """
    if skip:
        return
    cache: dict[str, dict | None] = {}
    for row in rows:
        data_dir = row.get("data_dir", "")
        if data_dir not in cache:
            cache[data_dir] = _compute_floor(data_dir)
        floor = cache[data_dir]
        if floor is None:
            continue
        row["copy_floor_sign_f1"] = round(floor["sign_f1"], 4)
        # The number a reader should actually look at: everything above zero is what the system
        # adds over retrieving the nearest training sentence and copying its gloss verbatim.
        row["sign_f1_above_floor"] = round(row["sign_f1"] - floor["sign_f1"], 4)


def _compute_floor(data_dir: str) -> dict | None:
    d = Path(data_dir)
    test_p, pool_p = d / "test.jsonl", d / "example_pool.jsonl"
    if not (test_p.exists() and pool_p.exists()):
        print(f"  ! no copy floor for {data_dir or '<unset>'}: split files not found. Conditions "
              f"on it get a bare score with nothing to read it against.")
        return None
    test = [json.loads(x) for x in test_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    pool = [json.loads(x) for x in pool_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    floor = copy_floor([r["text"] for r in test], [r["gloss"] for r in test],
                       [r["text"] for r in pool], [r["gloss"] for r in pool])
    print(f"  copy floor for {data_dir}: sign-F1 {floor['sign_f1']:.4f} "
          f"(n={floor['n']}, pool={len(pool)})")
    return floor


def _significance_cols(rows: list[dict], run_preds: dict[int, list[dict]]) -> None:
    """Attach paired-bootstrap delta / CI / p-value vs. the baseline of the SAME
    (dataset, model, data_dir).

    Grouping on dataset alone would silently compare arms across models: once the ASLLRP
    conditions existed on both gemma4 and Azure gpt-5-mini, every Azure arm was being scored
    against the *gemma4* baseline, so the "delta" mixed a model change into a condition change.
    Each (dataset, model) is its own comparison family -- which is also what
    docs/decision_log.md 2026-07-25 pre-registers.

    `data_dir` joined that key on 2026-08-09. `dataset` is a free-text config label and does NOT
    identify the test set: every ASLLRP config carries `dataset: asllrp` whichever split it points
    at, so `asllrp_paper_baseline` (368 paper-split sentences) and `asllrp_baseline` (220
    document-split sentences) landed in one family and got a `delta_vs_baseline` computed across
    two different test sets. `data_dir` is the ground truth for which split a run used, and keying
    on it makes that class of comparison structurally impossible rather than a naming convention
    anyone has to remember. The label stays free-text on purpose -- `REAL_ASL_DATASETS` keys off
    it to enable the reachable-token metric, so a split-specific `dataset` value would silently
    disable that instead.

    Pairing is by source sentence (intersection), so runs on partially different slices are
    compared only on shared items; `sig_n` records how many. Baseline rows get blank cells.

    Baseline selection prefers an EXACT `"<dataset>_baseline"` condition name. Falling back to a
    name that merely CONTAINS "baseline" is safe within a single split but still ambiguous when a
    split holds more than one baseline-shaped condition -- e.g. the paper split's plain 8-shot
    `asllrp_paper_baseline` vs. the full-pool `asllrp_baseline_multiprompt`, which answer
    different questions. Where the fallback is ambiguous this leaves the cells blank rather than
    picking by directory-listing order: a silently-arbitrary baseline produces a number that looks
    real. Use `scripts/compare_conditions.py` to name both sides of such a comparison explicitly.
    """
    by_dataset: dict[tuple[str, str, str], list[int]] = {}
    for i, row in enumerate(rows):
        key = (row["dataset"], row.get("model", ""), row.get("data_dir", ""))
        by_dataset.setdefault(key, []).append(i)

    for (dataset, _model, _data_dir), idxs in by_dataset.items():
        base_i = next((i for i in idxs if rows[i]["condition"] == f"{dataset}_baseline"), None)
        if base_i is None:
            loose = [i for i in idxs if "baseline" in rows[i]["condition"]]
            if len(loose) > 1:
                names = ", ".join(sorted(rows[i]["condition"] for i in loose))
                print(f"  ! {dataset}: no exact '{dataset}_baseline' and {len(loose)} "
                      f"baseline-shaped conditions ({names}) -- leaving delta_vs_baseline blank. "
                      f"Use scripts/compare_conditions.py to name both sides explicitly.")
                continue
            base_i = loose[0] if loose else None
        if base_i is None:
            continue
        base = {" ".join(p["source"].split()): p for p in run_preds[base_i]}
        for i in idxs:
            if i == base_i:
                continue
            paired = [
                (base[k]["hypothesis"], p["hypothesis"], p["reference"])
                for p in run_preds[i]
                if (k := " ".join(p["source"].split())) in base
            ]
            if len(paired) < 10:
                continue
            hyps_a, hyps_b, refs = map(list, zip(*paired))
            r = paired_bootstrap_bleu(hyps_a, hyps_b, refs)
            rows[i]["delta_vs_baseline"] = round(r["delta"], 4)
            rows[i]["delta_ci95"] = f"[{r['ci_low']:+.4f},{r['ci_high']:+.4f}]"
            rows[i]["p_vs_baseline"] = round(r["p_value"], 3)
            rows[i]["sig_n"] = r["n"]


def _row_identity(df: pd.DataFrame) -> pd.Series:
    """Identity of a summary row: (condition, model, data_dir), not condition alone.

    Merging on the condition name alone means a freshly-scanned `baseline` on one model evicts a
    historical `baseline` on another -- they are different experiments that happen to share a
    label. Columns absent from an older summary (written before `model` or `data_dir` existed)
    contribute an empty string, so legacy rows still match by name and are neither duplicated nor
    silently dropped.
    """
    parts = [df[c].fillna("").astype(str) if c in df.columns
             else pd.Series([""] * len(df), index=df.index)
             for c in ("condition", "model", "data_dir")]
    return parts[0] + "\x00" + parts[1] + "\x00" + parts[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/")
    ap.add_argument("--out", default="results/summary.csv")
    ap.add_argument("--nmm-gold", default="data/processed/nmm_gold.jsonl",
                    help="human-adjudicated NMM labels (JSONL); NMM P/R is skipped if absent")
    ap.add_argument("--no-merge", action="store_true",
                    help="overwrite --out entirely instead of merging with its existing rows "
                         "(default merges: see MERGE SAFETY in the module docstring)")
    ap.add_argument("--no-floor", action="store_true",
                    help="skip the 1-NN copy floor columns (they need the sentence-transformers "
                         "embedding model). Every gloss score is uninterpretable without a floor "
                         "for its own split -- use only for a quick metrics-only rerun.")
    args = ap.parse_args()

    gold = load_gold(args.nmm_gold) if Path(args.nmm_gold).exists() else None

    # Raw run directories are gitignored and timestamped, so a condition legitimately gets rerun
    # (a bug fix, a rerun after an outage) and multiple directories can share one `config.name`.
    # A fresh scan that appended every directory as its own row put same-named reruns side by
    # side in the same (dataset, model) group; `_significance_cols` then picked one as "the"
    # baseline and scored the OTHER reruns of the identical condition against it, producing
    # self-vs-self entries (delta=0.0, p=1.0) that read like real ablation results. Directory
    # names sort chronologically (ISO8601 timestamp suffix), so the fix is to keep only the
    # latest run per condition name; older ones stay on disk for audit but don't reach the table.
    # The key is (name, model, split), NOT name alone. A condition name is not a unique
    # experiment: the same name is legitimately run on different models and different splits, and
    # keying on the name alone made those collide. Caught live on 2026-08-12 -- a 2-sentence smoke
    # run of `baseline` on one model silently replaced a complete 80-sentence `baseline` result on
    # another, and the summary showed no sign the sample size had changed. The PR #4 behaviour this
    # replaces is preserved exactly where it matters: a genuine RERUN (same name, same model, same
    # split) still collapses to the latest, so `_significance_cols` cannot score a rerun against
    # itself.
    latest_by_condition: dict[tuple[str, str, str], Path] = {}
    run_n: dict[Path, int] = {}
    for run in sorted(Path(args.results_dir).glob("*/manifest.json")):
        try:
            manifest_head = json.loads(run.read_text(encoding="utf-8"))
            cfg = manifest_head["config"]
            name = cfg["name"]
            key = (name, (cfg.get("llm") or {}).get("model", ""), cfg.get("data_dir", ""))
            run_n[run] = manifest_head.get("n") or 0
        except (KeyError, json.JSONDecodeError) as e:
            # Not every manifest.json under results/ came from run_experiment.py -- the PoC
            # comparison script writes its LLM config under the same key, with no `name`. One such
            # directory used to abort the whole aggregation with a bare KeyError, so `make eval`
            # simply stopped working for anyone who had run that script, with nothing pointing at
            # the cause. Skip it loudly instead: a foreign manifest is not an emergency, but a
            # silently missing condition would be.
            print(f"  ! skipping {run.parent.name}: not a run_experiment manifest ({type(e).__name__})")
            continue
        if key in latest_by_condition:
            prev = latest_by_condition[key]
            print(f"  superseded: {prev.parent.name} -> {run.parent.name} "
                  f"(same condition {name!r}, same model and split; keeping the later run)")
            # A rerun that covers far fewer sentences is almost always a smoke test someone left
            # on disk, not a replacement result. Superseding still happens (the later run IS the
            # current one), but silently swapping a 643-sentence result for a 2-sentence one is
            # how a summary table starts lying, so say so loudly.
            if run_n.get(run, 0) and run_n.get(prev, 0) > 2 * run_n[run]:
                print(f"  ! WARNING: {run.parent.name} has n={run_n[run]} but supersedes "
                      f"n={run_n[prev]}. If that was a smoke run, delete its directory and "
                      f"re-run this script, or the summary will report the smaller sample.")
        latest_by_condition[key] = run

    rows, nmm_rows, run_preds = [], [], {}
    for run in sorted(latest_by_condition.values()):
        manifest = json.loads(run.read_text(encoding="utf-8"))
        # A budget-stopped run (--dry-run, or a cap hit mid-loop) covers only part of the test
        # set. Its BLEU is not comparable to a complete run's, so keep it out of the summary
        # rather than letting a 1-row probe sit next to a 220-row result.
        if manifest.get("budget_stopped"):
            print(f"  skipping {manifest['run_id']}: partial run "
                  f"({manifest['budget_stopped']}, n={manifest['n']})")
            continue
        preds = [json.loads(ln) for ln in (run.parent / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln]
        # A reference-free split (the discourse probe set) has no gold gloss to score against, by
        # design -- its items are judged by human coders answering a per-probe question, not by
        # n-gram overlap. Scoring it anyway emits an all-zero row INCLUDING a copy-floor of 0.000,
        # and a floor of zero makes every number above it look like it clears the bar. Keep those
        # rows out; see scripts/fill_probe_sheet.py for how probe runs are actually consumed.
        if not any(p.get("reference", "").strip() for p in preds):
            print(f"  skipping {manifest['run_id']}: reference-free split "
                  f"(n={len(preds)}) -- score it with the human coding sheet, not BLEU")
            continue
        lat = sorted(p["latency_s"] for p in preds)
        tags = Counter(t for p in preds for t in p["error_tags"])

        hyps = [p["hypothesis"] for p in preds]
        refs = [p["reference"] for p in preds]
        dataset = manifest["config"].get("dataset", "aslg_pc12")
        bc = bleu_components(hyps, refs)
        sf1 = sign_selection_f1(hyps, refs)

        row = {
            "condition": manifest["config"]["name"],
            # Self-label the dataset so a preliminary run (e.g. real-ASL NCSLGR) can never sit in the
            # summary as a bare number next to the ASLG-PC12 baseline. BLEU across datasets/conventions
            # is NOT comparable — see docs/datasets.md.
            "dataset": dataset,
            # The actual split this run scored on. `dataset` is a free-text label shared across
            # splits (every ASLLRP config says "asllrp"), so this is the only column that tells a
            # reader of summary.csv which test set a row's numbers came from -- and it is what
            # `_significance_cols` keys the comparison family on.
            "data_dir": manifest["config"].get("data_dir", ""),
            "n": len(preds),
            # PRIMARY metric first, deliberately: on 9.6-token glosses BLEU-4's 4-gram PRECISION is
            # ~1% (0.3-0.7% without retrieval), but because BLEU-N is a geometric mean that term is
            # the LARGEST driver of between-condition differences, not a negligible one -- 43% of
            # the rag-vs-baseline gap, against 9% for the unigram term. So BLEU-4 here rests on its
            # noisiest component, and it is a corpus-level ratio so no paired t-test is valid on
            # it. sign_f1 is a per-sentence average of multiset lexical-core overlap. Read it
            # against `copy_floor_sign_f1` below -- alone it is uninterpretable, because the
            # achievable score depends heavily on how the split was built (measured copy floors
            # range 0.32-0.51 across this project's splits). See evaluation/sign_selection.py.
            "sign_f1": round(sf1["f1"], 4),
            "sign_precision": round(sf1["precision"], 4),
            "sign_recall": round(sf1["recall"], 4),
            "bleu4": round(bc["bleu4"], 4),
            "p1": round(bc["p1"], 1),
            "brevity": round(bc["brevity_penalty"], 3),
            "chrf": round(corpus_chrf(hyps, refs), 4),
            "exact_match": round(exact_match(hyps, refs), 4),
            "rougeL": round(rouge_l(hyps, refs), 4),
            "avg_prompt_tokens": round(sum(p["prompt_tokens"] for p in preds) / len(preds)),
            "latency_p50_s": round(lat[len(lat) // 2], 2),
            "latency_p95_s": round(lat[int(len(lat) * 0.95)], 2),
            "cost_usd": round(manifest["total_cost_usd"], 4),
            "oov_rate": round(sum(bool(p["oov"]) for p in preds) / len(preds), 3),
            **{f"err_{k}": v for k, v in tags.items()},
            "prompt_hash": manifest["gloss_prompt_hash"],
            "model": manifest["config"]["llm"]["model"],
        }
        if dataset in REAL_ASL_DATASETS:
            n_hyps = [normalize_real_asl(h) for h in hyps]
            n_refs = [normalize_real_asl(r) for r in refs]
            row["bleu4_norm"] = round(bleu_components(n_hyps, n_refs)["bleu4"], 4)
            row["chrf_norm"] = round(corpus_chrf(n_hyps, n_refs), 4)
        if gold is not None:
            cols, scores = _nmm_row(preds, gold)
            row.update(cols)
            for label in NMM_LABELS:
                if label in scores:
                    nmm_rows.append({
                        "condition": manifest["config"]["name"],
                        # Fall back to the directory name: it identifies the run just as well,
                        # and a missing key here should not abort the whole aggregation.
                        "run_id": manifest.get("run_id", run.parent.name),
                        "label": label,
                        "n": cols["nmm_n"],
                        **{k: round(v, 4) for k, v in scores[label].items()},
                    })
        run_preds[len(rows)] = preds
        rows.append(row)

    _floor_cols(rows, skip=args.no_floor)
    _significance_cols(rows, run_preds)

    df = pd.DataFrame(rows)

    if not args.no_merge and Path(args.out).exists():
        old = pd.read_csv(args.out)
        carried = old[~_row_identity(old).isin(set(_row_identity(df)))]
        if len(carried):
            print(f"\nMerging with existing {args.out}: carrying forward "
                  f"{len(carried)} historical row(s) whose raw run dir is gone locally "
                  f"({sorted(carried['condition'])}); {len(df)} row(s) freshly scanned.")
        df = pd.concat([carried, df], ignore_index=True, sort=False)

    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))
    print(f"\n-> {args.out}")

    if gold is None:
        print(f"\nNMM P/R not scored: no gold labels at {args.nmm_gold}. "
              "Build them with scripts/nmm_annotation.py (rubric: docs/nmm_annotation_rubric.md); "
              "paper targets are precision 0.91 / recall 0.97.")
    elif nmm_rows:
        nmm_out = Path(args.out).parent / "nmm_summary.csv"
        nmm_df = pd.DataFrame(nmm_rows)
        # Same merge safety as --out, and for the same reason: this file is tracked, the raw run
        # dirs behind it are not. Writing it wholesale destroyed 20 of 33 rows on 2026-08-12 --
        # every condition whose run directory no longer existed simply vanished, with no warning,
        # because only conditions present in THIS scan produce rows.
        if not args.no_merge and nmm_out.exists():
            old_nmm = pd.read_csv(nmm_out)
            carried = old_nmm[~old_nmm["condition"].isin(set(nmm_df["condition"]))]
            if len(carried):
                print(f"\nMerging with existing {nmm_out}: carrying forward {len(carried)} "
                      f"historical NMM row(s) ({sorted(set(carried['condition']))}).")
            nmm_df = pd.concat([carried, nmm_df], ignore_index=True, sort=False)
        nmm_df.to_csv(nmm_out, index=False)
        print("\nPer-label NMM scores (paper per-label targets: y/n-Q .98/.93, wh-Q .93/.98, "
              "negation .79/1.00, conditional .95/~.95):")
        print(nmm_df.to_string(index=False))
        print(f"-> {nmm_out}")

    print("\nReminders: (1) bleu4_norm/chrf_norm are the deliberately lossy reachable-token "
          "scores for real-ASL notation — report alongside raw, never against the paper's 0.276. "
          "(2) A delta with p_vs_baseline > 0.05 or a CI spanning zero is NOT a finding. "
          "(3) BLEU on ASLG-PC12 is measured against RULE-GENERATED glosses — not ASL quality; "
          "the error columns and the human coding pass are what the argument actually rests on.")


if __name__ == "__main__":
    main()
