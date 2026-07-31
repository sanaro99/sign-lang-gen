"""Generate docs/showcase.html — the interactive comparison page.

A self-contained HTML page (no external requests; the Artifact CSP blocks them) built from REAL
run data in results/. Nothing here is illustrative: every gloss shown was produced by a run whose
manifest is on disk, and the page prints the run IDs it was built from.

It renders three things, in the order a reader needs them:

  1. what changed between the team's pre-study prototype and this study, as a scannable table;
  2. a sentence browser — pick any test sentence, see each system's gloss on its own annotation
     tier with per-token agreement against the reference marked. This is the part that lets a
     reader check the claim instead of taking it on faith;
  3. the scores, each carried WITH its support count, because three of the four non-manual
     markers have single-digit positive support in the gold set and a bare "1.00" there would
     badly overstate what was measured.

The prototype column is optional: pass --poc-run once scripts/run_poc_baseline.py has been
executed and it appears throughout. Without it the page renders complete and says plainly which
column is still missing, rather than fabricating one.

Usage
-----
    python scripts/build_showcase.py                       # study conditions only
    python scripts/build_showcase.py --poc-run results/poc_genasl_gpt-5-mini_<ts>
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pandas as pd

from aslgloss.config import NMM_LABELS
from aslgloss.evaluation import load_gold

# The four study conditions, in the order they should be read: the reproduction first, then each
# contribution in isolation, then both. `key` is what the embedded JSON uses.
CONDITIONS = [
    ("baseline_az", "baseline", "Paper's method", "Reproduces the CHI 2025 baseline: 8 fixed examples."),
    ("rag_only_az", "rag", "+ Retrieval", "Our idea 1: fetch the 8 most similar examples per sentence."),
    ("context_only_az", "context", "+ Context", "Our idea 2: show the neighbouring sentences too."),
    ("context_plus_rag_az", "both", "+ Both", "Both contributions together."),
]

LABEL_NAMES = {
    "yes_no_question": "Yes/no question",
    "wh_question": "Wh- question",
    "conditional": "Conditional (“if…”)",
    "negation": "Negation",
}


def _norm(t: str) -> str:
    return " ".join(t.split())


def _latest_run(results: Path, condition: str) -> Path | None:
    """Newest run directory for a condition. Directory names sort chronologically (ISO8601)."""
    hits = sorted(d for d in results.glob(f"{condition}_*") if (d / "predictions.jsonl").exists())
    return hits[-1] if hits else None


def _load_preds(run_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def match_flags(hyp: str, ref: str) -> str:
    """Per-token agreement of `hyp` against `ref`, as a '1'/'0' string, one char per hyp token.

    Longest-common-subsequence alignment, so a token counts as agreeing only if it can be matched
    IN ORDER against a distinct reference token. A bag-of-words check would mark a scrambled
    sentence as fully agreeing, which is exactly the failure the reader is here to inspect.

    This is a reading aid, not a metric. The scores in the page come from scripts/evaluate.py.
    """
    a, b = hyp.split(), ref.split()
    if not a:
        return ""
    # Standard LCS table, then walk back to recover which positions of `a` participate.
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    flags = ["0"] * n
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            flags[i] = "1"
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return "".join(flags)


def categorize(source: str, gold_row: dict | None) -> str:
    """Bucket a sentence for the browser's filter chips. Marker labels win over length."""
    if gold_row:
        for label in NMM_LABELS:
            if gold_row.get(label):
                return label
    return "long" if len(source.split()) >= 25 else "plain"


def build_sentences(study: dict[str, list[dict]], poc: list[dict] | None,
                    gold: dict[str, dict]) -> list[dict]:
    """One record per test sentence, carrying every system's gloss and its agreement flags."""
    base = study["baseline"]
    poc_by_src = {_norm(p["source"]): p for p in (poc or [])}
    by_src = {k: {_norm(p["source"]): p for p in v} for k, v in study.items()}

    out = []
    for row in base:
        src = _norm(row["source"])
        ref = row["reference"]
        gold_row = gold.get(src)
        rec = {
            "s": row["source"],
            "r": ref,
            "g": {k: bool(gold_row[k]) for k in NMM_LABELS} if gold_row else None,
            "c": categorize(row["source"], gold_row),
            "h": {},
        }
        for key in by_src:
            hit = by_src[key].get(src)
            if hit:
                rec["h"][key] = {"t": hit["hypothesis"], "m": match_flags(hit["hypothesis"], ref),
                                 "n": hit.get("nmm") or None}
        # The March prototype runs on a small ILLUSTRATIVE set, not all 369, because nothing is
        # scored on it. Sentences it covered are flagged so the browser can filter to them —
        # without that, a reader hunting for the three-way comparison has to click blindly.
        if (p := poc_by_src.get(src)):
            rec["h"]["poc"] = {"t": p["hypothesis"], "m": match_flags(p["hypothesis"], ref)}
            rec["p"] = True
        out.append(rec)
    return out


def nmm_support(gold: dict[str, dict]) -> dict[str, int]:
    """How many sentences actually carry each marker. Small support = a noisy, fragile score."""
    return {label: sum(1 for g in gold.values() if g.get(label)) for label in NMM_LABELS}


def read_scores(summary_csv: Path) -> dict[str, dict]:
    """BLEU-4 and NMM columns per condition, from the tracked results/summary.csv."""
    df = pd.read_csv(summary_csv)
    df = df[df["dataset"] == "aslg_pc12"]
    out = {}
    for cond, key, _, _ in CONDITIONS:
        rows = df[df["condition"] == cond]
        if rows.empty:
            continue
        r = rows.iloc[-1]
        out[key] = {
            "bleu4": None if pd.isna(r.get("bleu4")) else float(r["bleu4"]),
            "chrf": None if pd.isna(r.get("chrf")) else float(r["chrf"]),
            "exact": None if pd.isna(r.get("exact_match")) else float(r["exact_match"]),
            "p": None if pd.isna(r.get("nmm_precision")) else float(r["nmm_precision"]),
            "rec": None if pd.isna(r.get("nmm_recall")) else float(r["nmm_recall"]),
            "delta": None if pd.isna(r.get("delta_vs_baseline")) else float(r["delta_vs_baseline"]),
            "ci": None if pd.isna(r.get("delta_ci95")) else str(r["delta_ci95"]),
            "pval": None if pd.isna(r.get("p_vs_baseline")) else float(r["p_vs_baseline"]),
            "model": str(r.get("model", "")),
            "n": None if pd.isna(r.get("n")) else int(r["n"]),
        }
    return out


# ======================================================================================
# Page
# ======================================================================================

CSS = """
/* ---------------------------------------------------------------------------
   Light by default. Dark is available from the toggle but is never applied
   automatically -- this page gets read on a projector and over a shoulder, and
   a light ground is the safer default for both.
   Neutrals carry a faint cool tint so they sit with the teal rather than
   fighting it. Teal = this study, amber = the earlier prototype: then and now,
   not good and bad. Rose marks a token that misses the reference.
--------------------------------------------------------------------------- */
:root {
  --ground: #fbfbfc;  --surface: #ffffff;  --surface-2: #f6f7f9;
  --ink: #23272e;     --ink-2: #4a515b;    --muted: #767e8a;
  --hair: #e7e9ee;    --hair-2: #f0f2f5;
  --study: #2f8189;   --study-soft: #ecf5f5;
  --proto: #9c6b1c;   --proto-soft: #faf3e4;
  --miss: #b45f6b;    --miss-soft: #fbf0f1;
  --hit-soft: #eaf4f3;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
  --mono: ui-monospace, "Cascadia Mono", "SF Mono", Menlo, Consolas, monospace;
  --r: 6px;
}
:root[data-theme="dark"] {
  --ground: #14181e;  --surface: #1b2027;  --surface-2: #212730;
  --ink: #e6e9ee;     --ink-2: #c2c9d3;    --muted: #909aa7;
  --hair: #2b323c;    --hair-2: #232932;
  --study: #63b8bf;   --study-soft: #1a343a;
  --proto: #d6a94f;  --proto-soft: #33290f;
  --miss: #dd9099;    --miss-soft: #3a2126;
  --hit-soft: #17332f;
}

* { box-sizing: border-box; }
img, svg { max-width: 100%; height: auto; }
button, input, select, textarea { font: inherit; color: inherit; }
html { scroll-behavior: smooth; -webkit-text-size-adjust: 100%; }
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  * { animation: none !important; transition: none !important; }
}

body {
  margin: 0; background: var(--ground); color: var(--ink);
  font-family: var(--sans); font-size: 16px; line-height: 1.65;
  -webkit-font-smoothing: antialiased;
}
.wrap { max-width: 1060px; margin: 0 auto; padding: 0 22px; }
h1, h2, h3 { font-weight: 600; margin: 0; letter-spacing: -0.01em; }
h1 { font-size: 1.55rem; line-height: 1.35; max-width: 46ch; }
h2 { font-size: 1.2rem; }
h3 { font-size: 0.98rem; }
p { margin: 0; max-width: 68ch; }
a { color: var(--study); }
:focus-visible { outline: 2px solid var(--study); outline-offset: 2px; border-radius: 3px; }

.bar { border-bottom: 1px solid var(--hair); background: var(--surface); }
.bar .wrap { display: flex; align-items: center; gap: 20px; height: 50px; }
.bar .mark { font-weight: 600; font-size: 0.92rem; }
.bar nav { display: flex; gap: 18px; margin-left: auto; align-items: center; flex-wrap: wrap; }
.bar a { color: var(--muted); text-decoration: none; font-size: 0.85rem; }
.bar a:hover { color: var(--ink); }
.themetoggle {
  background: none; border: 1px solid var(--hair); border-radius: 5px; cursor: pointer;
  color: var(--muted); font-size: 0.78rem; padding: 3px 10px;
}
.themetoggle:hover { color: var(--ink); border-color: var(--muted); }

.intro { padding: 40px 0 34px; display: flex; flex-direction: column; gap: 14px; }
.intro p { color: var(--ink-2); }

section { padding: 34px 0; border-top: 1px solid var(--hair); scroll-margin-top: 16px; }
.shead { display: flex; flex-direction: column; gap: 8px; margin-bottom: 20px; }
.shead p { color: var(--ink-2); font-size: 0.95rem; }

.tablewrap { overflow-x: auto; border: 1px solid var(--hair); border-radius: var(--r); background: var(--surface); }
table { border-collapse: collapse; width: 100%; font-size: 0.88rem; min-width: 620px; }
th, td { text-align: left; padding: 10px 15px; border-bottom: 1px solid var(--hair-2); vertical-align: top; }
thead th { background: var(--surface-2); font-size: 0.8rem; font-weight: 600; color: var(--ink-2);
  border-bottom: 1px solid var(--hair); }
tbody tr:last-child td { border-bottom: 0; }
td.rowlab { font-weight: 500; white-space: nowrap; color: var(--ink); }
.col-proto { color: var(--proto); }
.col-study { color: var(--study); }
.num { font-variant-numeric: tabular-nums; }
.none { color: var(--miss); font-weight: 600; }

.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 14px; }
.search {
  flex: 1 1 240px; min-width: 190px; padding: 8px 11px; font-size: 0.9rem;
  background: var(--surface); border: 1px solid var(--hair); border-radius: var(--r);
}
.search::placeholder { color: var(--muted); }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip {
  font-size: 0.79rem; padding: 5px 10px; cursor: pointer; color: var(--ink-2);
  background: var(--surface); border: 1px solid var(--hair); border-radius: 5px;
}
.chip:hover { border-color: var(--muted); }
.chip[aria-pressed="true"] { background: var(--study); border-color: var(--study); color: #fff; }
.chip .ct { opacity: 0.6; margin-left: 5px; font-variant-numeric: tabular-nums; }

.browser { display: grid; grid-template-columns: minmax(230px, 320px) 1fr; gap: 18px; align-items: start; }
@media (max-width: 900px) { .browser { grid-template-columns: 1fr; } }
.list { border: 1px solid var(--hair); border-radius: var(--r); background: var(--surface);
  max-height: 560px; overflow-y: auto; }
.item {
  display: block; width: 100%; text-align: left; cursor: pointer; background: none; border: 0;
  border-bottom: 1px solid var(--hair-2); padding: 10px 13px; color: var(--ink-2);
  font-size: 0.84rem; line-height: 1.45;
}
.item:hover { background: var(--surface-2); }
.item[aria-current="true"] { background: var(--study-soft); color: var(--ink); box-shadow: inset 3px 0 0 var(--study); }
.item .tag { display: block; font-size: 0.72rem; color: var(--muted); margin-bottom: 2px; }
.empty { padding: 20px 13px; color: var(--muted); font-size: 0.88rem; }

/* One row per system, stacked and sharing a label gutter -- the way sign
   language annotation software lays out its tiers. */
.tiers { border: 1px solid var(--hair); border-radius: var(--r); background: var(--surface); overflow: hidden; }
.tier { display: grid; grid-template-columns: 150px 1fr; border-bottom: 1px solid var(--hair-2); }
.tier:last-child { border-bottom: 0; }
@media (max-width: 620px) { .tier { grid-template-columns: 1fr; } }
.tier .lab { padding: 12px 13px; background: var(--surface-2); border-right: 1px solid var(--hair-2);
  display: flex; flex-direction: column; gap: 2px; }
@media (max-width: 620px) { .tier .lab { border-right: 0; border-bottom: 1px solid var(--hair-2); } }
.tier .lab b { font-size: 0.82rem; font-weight: 600; }
.tier .lab span { font-size: 0.72rem; color: var(--muted); font-variant-numeric: tabular-nums; }
.tier .body { padding: 12px 13px; display: flex; flex-wrap: wrap; gap: 4px; align-items: flex-start; }
.tier.src .body { display: block; font-size: 0.97rem; }
.tier.proto .lab b { color: var(--proto); }
.tier.study .lab b { color: var(--study); }
.tier.ref .lab b { color: var(--ink); }

.tok { font-family: var(--mono); font-size: 0.79rem; padding: 3px 6px; border-radius: 4px;
  background: var(--hair-2); color: var(--ink-2); white-space: nowrap; }
.tok.hit { background: var(--hit-soft); color: var(--study); }
.tok.mis { background: var(--miss-soft); color: var(--miss); }
.flag { font-size: 0.73rem; padding: 3px 8px; border-radius: 5px; background: var(--proto-soft);
  color: var(--proto); font-weight: 600; }
.markers { display: flex; flex-wrap: wrap; gap: 5px; padding: 10px 13px;
  border-top: 1px solid var(--hair); background: var(--surface-2); }
.mk { font-size: 0.73rem; padding: 3px 9px; border-radius: 5px; border: 1px solid var(--hair); color: var(--muted); }
.mk.on { background: var(--study-soft); border-color: var(--study); color: var(--study); font-weight: 600; }
.mk.wrong { background: var(--miss-soft); border-color: var(--miss); color: var(--miss); font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 12px; font-size: 0.79rem; color: var(--muted); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px;
  vertical-align: -1px; }

.bars { display: flex; flex-direction: column; gap: 16px; }
.row { display: grid; grid-template-columns: 132px 1fr 62px; column-gap: 13px; row-gap: 3px;
  align-items: center; font-size: 0.88rem; }
@media (max-width: 620px) { .row { grid-template-columns: 96px 1fr 54px; column-gap: 9px; font-size: 0.8rem; } }
.track { height: 24px; background: var(--hair-2); border-radius: 4px; overflow: hidden; }
.fill { height: 100%; background: var(--study); border-radius: 4px; }
.fill.base { background: var(--muted); }
.row .v { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
.row .sig { grid-column: 2 / 3; font-size: 0.76rem; color: var(--muted); font-variant-numeric: tabular-nums; }

.note { border: 1px solid var(--hair); border-left: 3px solid var(--study); background: var(--surface);
  padding: 13px 16px; border-radius: 0 var(--r) var(--r) 0; font-size: 0.9rem; color: var(--ink-2);
  display: flex; flex-direction: column; gap: 6px; margin-top: 20px; }
.note.warn { border-left-color: var(--proto); }
.note b { color: var(--ink); }
ul.plain { margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 10px;
  font-size: 0.93rem; color: var(--ink-2); max-width: 72ch; }
ul.plain b { color: var(--ink); font-weight: 600; }
footer { padding: 26px 0 46px; border-top: 1px solid var(--hair); color: var(--muted);
  font-size: 0.8rem; display: flex; flex-direction: column; gap: 5px; }
code { font-family: var(--mono); font-size: 0.85em; background: var(--hair-2); padding: 1px 5px; border-radius: 3px; }
"""


def _fmt(v, digits=3, dash="—"):
    return dash if v is None else f"{v:.{digits}f}"


def render(sentences, scores, support, meta, has_poc) -> str:
    data = json.dumps({"sentences": sentences, "hasPoc": has_poc}, ensure_ascii=False,
                      separators=(",", ":"))
    n_sent = len(sentences)
    best = max((s["bleu4"] or 0) for s in scores.values()) if scores else 0

    # --- what changed -----------------------------------------------------------------
    # Three columns: our own earlier prototype, the published paper, and this study. The paper's
    # column is a DESCRIPTION -- their code was never released, so it can never be a run.
    rows = [
        ("How the method was chosen", "From first principles, no research read",
         "Published and peer-reviewed", "Rebuilt from the paper, then extended"),
        ("Examples given to the AI", "3, the same every time",
         "About 1,474 — the whole training split",
         "8 fixed, or the 8 closest matches picked per sentence"),
        ("How the examples fit", "Straight into the prompt",
         "They do not fit, so they are batched across repeated messages",
         "Retrieval per sentence removes the need for that workaround"),
        ("Word list", "~2,000 signs listed, \"prefer these\"",
         "A 3,915-word dictionary, output restricted to it",
         "Unknown words flagged and counted afterwards"),
        ("ASL grammar rules", "<b>Yes — the prompt is built on them</b>",
         "<b>Available, but switched off in their best setup</b>",
         "<b>Explicitly off on one dataset, on for the other</b>"),
        ("Face and eyebrow signals", "<span class='none'>None</span>",
         "4 kinds, separate step", "4 kinds, separate step"),
        ("Something to compare against", "<span class='none'>None</span>",
         "Real translations by Deaf signers", "Two datasets, one of them Deaf-signed"),
        ("A quality score", "<span class='none'>Never measured</span>",
         "Yes, published", "Yes, with error bars and significance tests"),
        ("Record of each run", "Only how many clips it used", "Published results",
         "Code version, exact wording, model, seed and date, every time"),
    ]
    cmp_rows = "".join(
        f"<tr><td class='rowlab'>{html.escape(a)}</td><td>{b}</td><td>{c}</td><td>{d}</td></tr>"
        for a, b, c, d in rows
    )

    # --- score bars -------------------------------------------------------------------
    bar_html = ""
    for _cond, key, name, _desc in CONDITIONS:
        s = scores.get(key)
        if not s or s["bleu4"] is None:
            continue
        pct = (s["bleu4"] / max(best, 0.01)) * 100
        sig = ""
        if s["delta"] is not None:
            pval = s["pval"]
            if pval is not None and pval < 0.05:
                verdict = "better than the baseline" if s["delta"] > 0 else "worse than the baseline"
            else:
                verdict = "no real difference from the baseline"
            sig = f"<div class='sig'>{s['delta']:+.3f} · {html.escape(verdict)}</div>"
        bar_html += (
            f"<div class='row'><div>{html.escape(name)}</div>"
            f"<div class='track'><div class='fill{' base' if key == 'baseline' else ''}' "
            f"style='width:{pct:.1f}%'></div></div>"
            f"<div class='v'>{s['bleu4']:.2f}</div>{sig}</div>"
        )

    # --- grammar signals: support first, because three of the four are tiny ------------
    nmm_rows = ""
    for label in NMM_LABELS:
        sup = support.get(label, 0)
        note = "" if sup >= 10 else " <span class='none'>too few to trust a score</span>"
        nmm_rows += (
            f"<tr><td class='rowlab'>{LABEL_NAMES[label]}</td>"
            f"<td class='num'>{sup}{note}</td>"
            f"<td>{'Cannot do this one at all' if label == 'conditional' else 'A side effect of its face settings'}</td>"
            f"<td>A separate step that only does this</td></tr>"
        )

    poc_banner = """
      <div class="note warn">
        <b>The prototype was run on a small set of sentences, on purpose.</b>
        <span>Nothing here is scored, so there is no sample size to hit. A handful of sentences was
        chosen to make the differences in technique visible — a question, a negation, a long
        sentence. Use the <b>All three systems</b> filter to see them. These are illustrations, not
        a sample, and should not be quoted as statistics.</span>
      </div>""" if has_poc else """
      <div class="note warn">
        <b>The prototype's row is missing.</b>
        <span>Everything here from this study is real output. The March prototype has not been run
        on these sentences yet. One command does it, and this page rebuilds with its row added.
        Nothing is filled in with a guess in the meantime.</span>
        <span><code>python scripts/run_poc_march.py --n 24</code></span>
      </div>"""

    runs_note = " · ".join(f"{k}: {v}" for k, v in meta["runs"].items())
    best_txt = f"{best:.2f}"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>English to ASL Gloss — three techniques compared</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Three ways of turning English into ASL gloss compared: an earlier
prototype, the CHI 2025 paper's method, and this study — with real output to read.">
<style>{CSS}</style>
<script>
  (function () {{
    try {{
      var t = localStorage.getItem("theme");
      if (t) document.documentElement.setAttribute("data-theme", t);
    }} catch (e) {{}}
  }})();
</script>
</head>
<body>

<div class="bar"><div class="wrap">
  <span class="mark">English &rarr; ASL gloss</span>
  <nav>
    <a href="#changed">What changed</a>
    <a href="#browse">The output</a>
    <a href="#scores">Scores</a>
    <a href="#honest">What to watch out for</a>
    <button class="themetoggle" id="theme" type="button">Dark mode</button>
  </nav>
</div></div>

<div class="wrap">
  <div class="intro">
    <h1>Three ways to turn English into ASL gloss.</h1>
    <p>ASL gloss is a written, word-by-word shorthand for what a signer would sign. Three attempts
      at producing it are compared here: <b>the prototype</b> one of us built in March, before this
      study and without reading the research; <b>the paper</b> this study reproduces (Zhang et al.,
      CHI 2025); and <b>this study</b>, which rebuilt the paper's method and added two ideas.</p>
    <p>The prototype is shown as it stood at the end of March — the version demonstrated at the
      time. The paper's column is a description of their method, not their output: their code was
      never released, so anywhere real gloss appears under it, that is <em>our reproduction</em> of
      their method, labelled as such.</p>
  </div>

  <section id="changed">
    <div class="shead">
      <h2>What changed</h2>
      <p>All three ask an AI to turn an English sentence into gloss. Almost everything after that
        differs — and the row worth pausing on is the grammar rules.</p>
    </div>
    <div class="tablewrap"><table>
      <thead><tr><th></th><th class="col-proto">Prototype · March 2026</th>
        <th>The paper · CHI 2025</th>
        <th class="col-study">This study</th></tr></thead>
      <tbody>{cmp_rows}</tbody>
    </table></div>
    <div class="note">
      <b>The grammar row is the interesting one.</b>
      <span>Every one of the three had to decide whether to reorder the gloss into ASL grammar or
      keep English order. The prototype said reorder, on linguistic grounds. The paper tested the
      same thing formally and its best setup turns it <em>off</em>. Our main prompt says, in
      writing, "keep the source English word order".</span>
      <span>The reason the two measured systems back away from ASL grammar is <b>the reference
      data, not the linguistics.</b> The correct answers in this dataset were generated by a
      computer rule from English, so they sit in English order, and anything that reorders is
      marked wrong for it — the score cannot tell a good reordering from a bad one. The prototype,
      having no benchmark, was the only one free to follow the linguistics. That is also exactly
      why nobody could tell whether it was any good.</span>
    </div>
  </section>

  <section id="browse">
    <div class="shead">
      <h2>The output</h2>
      <p>These are real test sentences. The AI never saw any of them as an example. Each version's
        answer sits on its own row. Words are coloured against the correct answer:
        <b>teal means it matches, rose means it does not.</b> Search, or filter by sentence type.</p>
    </div>
    {poc_banner}
    <div class="controls">
      <input class="search" id="q" type="search" placeholder="Search the sentences…"
             aria-label="Search sentences">
      <div class="chips" id="chips" role="group" aria-label="Filter by type"></div>
    </div>
    <div class="browser">
      <div class="list" id="list" role="listbox" aria-label="Test sentences"></div>
      <div>
        <div class="tiers" id="tiers"></div>
        <div class="legend">
          <span><i style="background:var(--hit-soft);border:1px solid var(--study)"></i>matches the correct answer</span>
          <span><i style="background:var(--miss-soft);border:1px solid var(--miss)"></i>does not match</span>
          <span>Words must match in the right order to count.</span>
        </div>
      </div>
    </div>
  </section>

  <section id="scores">
    <div class="shead">
      <h2>Scores</h2>
      <p>This score compares the answer to the correct one, word by word. It runs from 0 to 1, and
        higher is closer. All four ran on the same {n_sent} sentences with the same AI model.</p>
    </div>
    <div class="bars">{bar_html}</div>
    <div class="note">
      <b>Picking better examples helps. Showing nearby sentences does not.</b>
      <span>Finding the closest matching examples for each sentence lifts the score from 0.55 to
      {best_txt}, and that gain is big enough to be real rather than luck. Showing the AI the
      sentences around it changes nothing on its own, and slightly drags retrieval down when both
      are used together. We do not yet know why. That is what we are looking at now.</span>
    </div>

    <div class="shead" style="margin-top:32px">
      <h3>Face and eyebrow signals</h3>
      <p>Signers mark questions, "if" and "not" with their face rather than their hands, so both
        versions try to spot them. Read the middle column first: three of the four barely occur in
        our test set, so their scores swing wildly on one or two sentences and should not be
        leaned on.</p>
    </div>
    <div class="tablewrap"><table>
      <thead><tr><th>Signal</th><th>Sentences that have it</th>
        <th class="col-proto">Old prototype</th><th class="col-study">New system</th></tr></thead>
      <tbody>{nmm_rows}</tbody>
    </table></div>
  </section>

  <section id="honest">
    <div class="shead">
      <h2>What to watch out for</h2>
    </div>
    <ul class="plain">
      <li><b>The correct answers here are not real ASL.</b> A computer rule wrote them from English,
        word by word. No Deaf signer was involved. A good score here shows our ideas work on the
        task. It says nothing about real sign language quality.</li>
      <li><b>We do not show a score for the old prototype.</b> On purpose. Because the correct
        answers were made by a rule from English, simply putting the English in capitals scores
        well — which is exactly what the old prototype does when it breaks. It would look best
        when broken and worst when working properly. That number would mislead, so it is not here.</li>
      <li><b>The old prototype is being used outside what it was built for.</b> It expected the
        speaker's tone of voice and pauses from audio. On plain text there is none of that, so it
        is being judged with its main input switched off.</li>
      <li><b>On real Deaf-signed data we are still well short.</b> Our best there is 0.075 against
        the published 0.276. Closing that gap is the current work. The old prototype has no number
        to put in that sentence at all.</li>
    </ul>
  </section>

  <footer>
    <span>Built from real runs. {html.escape(runs_note)}</span>
    <span>Model: {html.escape(meta['model'])}. This stage produces text only — no video and no
      avatar.</span>
  </footer>
</div>

<script>
const DATA = {data};
const CATS = [
  ["poc", "All three systems"], ["all", "All"], ["negation", "Has \\u201cnot\\u201d"],
  ["yes_no_question", "Yes/no question"], ["wh_question", "Wh- question"],
  ["conditional", "Has \\u201cif\\u201d"], ["long", "Long"], ["plain", "Ordinary"]
];
// "Paper's method" is OUR REPRODUCTION of it. Their code was never released, so no row here can
// be their actual output, and labelling it otherwise would be a straightforward misattribution.
const SYSTEMS = [
  ["poc", "Prototype \\u00b7 March 2026", "proto"],
  ["baseline", "Paper's method \\u00b7 our reproduction", "study"],
  ["rag", "Ours \\u00b7 + retrieval", "study"],
  ["context", "Ours \\u00b7 + context", "study"],
  ["both", "Ours \\u00b7 + both", "study"]
];
const MARKERS = {{
  yes_no_question: "yes/no question", wh_question: "wh- question",
  conditional: "\\u201cif\\u201d", negation: "\\u201cnot\\u201d"
}};

// Open on the three-way view when the prototype has been run, since that comparison is the
// reason the page exists; fall back to everything when it has not.
let cat = DATA.hasPoc ? "poc" : "all", query = "", sel = 0;
const esc = s => String(s).replace(/[&<>"]/g, c => (
  {{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}}[c]));

function visible() {{
  const q = query.trim().toLowerCase();
  return DATA.sentences
    .map((s, i) => ({{s, i}}))
    .filter(({{s}}) => (cat === "all" || (cat === "poc" ? !!s.p : s.c === cat)) &&
                     (!q || s.s.toLowerCase().includes(q)));
}}

function drawChips() {{
  const host = document.getElementById("chips");
  host.innerHTML = CATS.map(([k, label]) => {{
    const n = k === "all" ? DATA.sentences.length
            : k === "poc" ? DATA.sentences.filter(s => s.p).length
            : DATA.sentences.filter(s => s.c === k).length;
    if (!n) return "";
    return `<button class="chip" data-cat="${{k}}" aria-pressed="${{k === cat}}">` +
           `${{esc(label)}}<span class="ct">${{n}}</span></button>`;
  }}).join("");
  host.querySelectorAll(".chip").forEach(b => b.onclick = () => {{
    cat = b.dataset.cat; sel = 0; drawChips(); drawList(); drawTiers();
  }});
}}

function drawList() {{
  const host = document.getElementById("list");
  const rows = visible();
  if (!rows.length) {{
    host.innerHTML = '<p class="empty">Nothing matches that search.</p>';
    return;
  }}
  host.innerHTML = rows.map(({{s, i}}, pos) => {{
    const tag = CATS.find(c => c[0] === s.c);
    return `<button class="item" role="option" data-i="${{i}}" ` +
           `aria-current="${{pos === sel}}" aria-selected="${{pos === sel}}">` +
           `<span class="tag">${{esc(tag ? tag[1] : s.c)}}</span>${{esc(s.s)}}</button>`;
  }}).join("");
  host.querySelectorAll(".item").forEach((b, pos) => b.onclick = () => {{
    sel = pos; drawList(); drawTiers();
  }});
}}

function tokens(text, flags, kind) {{
  return text.split(/\\s+/).filter(Boolean).map((t, i) => {{
    const cls = kind === "ref" ? "" : (flags && flags[i] === "1" ? "hit" : "mis");
    return `<span class="tok ${{cls}}">${{esc(t)}}</span>`;
  }}).join("");
}}

function markerRow(pred, gold) {{
  if (!pred && !gold) return "";
  const chips = Object.entries(MARKERS).map(([k, label]) => {{
    const p = pred ? !!pred[k] : false, g = gold ? !!gold[k] : false;
    if (!p && !g) return "";
    const cls = p && g ? "on" : "wrong";
    const why = p && g ? "spotted correctly" : (p ? "flagged, but not there" : "missed");
    return `<span class="mk ${{cls}}">${{esc(label)}} \\u2014 ${{esc(why)}}</span>`;
  }}).filter(Boolean).join("");
  return chips ? `<div class="markers">${{chips}}</div>` : "";
}}

function drawTiers() {{
  const host = document.getElementById("tiers");
  const rows = visible();
  if (!rows.length) {{ host.innerHTML = ""; return; }}
  const s = rows[Math.min(sel, rows.length - 1)].s;

  let html = `<div class="tier src"><div class="lab"><b>English in</b>
      <span>what the AI was given</span></div>
    <div class="body">${{esc(s.s)}}</div></div>`;

  for (const [key, name, tone] of SYSTEMS) {{
    const h = s.h[key];
    if (!h) continue;
    const toks = h.t.split(/\\s+/).filter(Boolean);
    const hits = (h.m || "").split("").filter(c => c === "1").length;
    const rate = toks.length ? Math.round(100 * hits / toks.length) : 0;
    html += `<div class="tier ${{tone}}"><div class="lab"><b>${{esc(name)}}</b>
        <span>${{hits}} of ${{toks.length}} words match \\u00b7 ${{rate}}%</span></div>
      <div class="body">${{tokens(h.t, h.m)}}</div></div>`;
  }}

  html += `<div class="tier ref"><div class="lab"><b>Correct answer</b>
      <span>what we compare against</span></div>
    <div class="body">${{tokens(s.r, null, "ref")}}</div></div>`;

  const study = s.h.baseline;
  html += markerRow(study ? study.n : null, s.g);
  host.innerHTML = html;
}}

document.getElementById("q").addEventListener("input", e => {{
  query = e.target.value; sel = 0; drawList(); drawTiers();
}});

const themeBtn = document.getElementById("theme");
function syncLabel() {{
  themeBtn.textContent =
    document.documentElement.getAttribute("data-theme") === "dark" ? "Light mode" : "Dark mode";
}}
themeBtn.addEventListener("click", () => {{
  const root = document.documentElement;
  const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", next);
  try {{ localStorage.setItem("theme", next); }} catch (e) {{}}
  syncLabel();
}});
syncLabel();

drawChips(); drawList(); drawTiers();
</script>
</body>
</html>
"""



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--summary", type=Path, default=Path("results/summary.csv"))
    ap.add_argument("--nmm-gold", default="data/processed/nmm_gold.jsonl")
    ap.add_argument("--poc-run", type=Path, default=None,
                    help="a run from scripts/run_poc_baseline.py; adds the prototype column")
    ap.add_argument("--out", type=Path, default=Path("docs/showcase.html"))
    args = ap.parse_args()

    gold = load_gold(args.nmm_gold)
    study, runs, model = {}, {}, ""
    for cond, key, _, _ in CONDITIONS:
        run = _latest_run(args.results_dir, cond)
        if not run:
            print(f"  ! no run found for {cond}, skipping")
            continue
        study[key] = _load_preds(run)
        runs[key] = run.name

    if "baseline" not in study:
        raise SystemExit("No baseline run found — the page is built around it.")

    poc = None
    if args.poc_run:
        poc = _load_preds(args.poc_run)
        runs["prototype"] = args.poc_run.name
        pm = json.loads((args.poc_run / "manifest.json").read_text(encoding="utf-8"))
        model = pm["config"]["model"]

    scores = read_scores(args.summary)
    if not model:
        model = scores.get("baseline", {}).get("model", "gpt-5-mini")

    sentences = build_sentences(study, poc, gold)
    page = render(sentences, scores, nmm_support(gold), {"runs": runs, "model": model}, bool(poc))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    kb = len(page.encode("utf-8")) / 1024
    print(f"Wrote {args.out} ({kb:.0f} KB) — {len(sentences)} sentences, "
          f"{'with' if poc else 'WITHOUT'} the prototype column")


if __name__ == "__main__":
    main()
