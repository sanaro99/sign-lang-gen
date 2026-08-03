"""Run the team's MARCH 2026 prototype method on sentences from this study's test set.

Why this exists
---------------
Before this independent study began, a member of this team built a prototype (repo `asl-gen`) that
turned English into ASL gloss to drive a signing avatar. It was shown to the Professor in that
form. This script runs that method — verbatim — on this study's held-out sentences so the two
techniques can be put side by side with the CHI 2025 paper's method in
`docs/technique_comparison.md`.

WHICH VERSION, AND WHY IT MATTERS
---------------------------------
The prototype at the **end of March 2026** (commit `10d58ba`, 2026-03-11, the last before April)
translated English to gloss in `src/gloss/translator.py`: a single system prompt carrying explicit
ASL grammar rules plus its full list of available signs, three worked examples, and a plain
one-line uppercase gloss as output.

That is NOT the same system as `src/interpreter/` — the interpreter-persona prompt, its six JSON
few-shot examples, and its seven non-manual-marker intensity dials. That directory was committed
**2026-05-23**, two months later, and is out of scope. An earlier version of this script targeted
it by mistake; every conclusion drawn from that run was about code the Professor never saw.

Concretely, the March method has **no JSON, no parse-failure fallback, and no non-manual markers
at all**. Any comparison of marker detection against it is meaningless, and this script does not
attempt one.

What is reproduced faithfully
-----------------------------
* Its system prompt          -> prompts/poc_march_gloss.md   (verbatim, hashed)
* Its 1,998-sign vocabulary  -> prompts/poc_march_vocab.json (verbatim, hashed, from that commit)
* Its prompt assembly        -> `build_march_messages` below: the vocabulary is injected into the
                                system prompt exactly as `translator.py` did for cloud providers,
                                and the sentence is sent as a bare user message.
* Its output handling        -> `clean_gloss_line` below, ported from `GlossTranslator.translate`.

What cannot be reproduced
-------------------------
The prototype ran on gemini-2.0-flash or gpt-4o-mini, not gpt-5-mini. We use the same model as this
study's conditions so the comparison isolates the METHOD; that means it is not the exact model the
prototype used. Stated in the write-up rather than buried.

No scoring here, by design
--------------------------
This produces output to READ, not to score. Two reasons:

1. ASLG-PC12's references are rule-generated from POS-tagged English, so they reward English-like
   output and penalise restructuring — regardless of whether the restructuring is good. The March
   prompt is built entirely around restructuring rules (wh-signs last, negation after the verb,
   adjectives after nouns), so BLEU would punish it for following its own design. The metric cannot
   tell good restructuring from bad.
2. The deliverable is a technique comparison. No claim here rests on a sample size, which is why
   this defaults to a small illustrative set rather than the full 369.

Usage
-----
    python scripts/run_poc_baseline.py --n 24            # illustrative set, category-balanced
    python scripts/run_poc_baseline.py --n 24 --dry-run  # one sentence, then stop

Output: results/poc_march_<model>_<timestamp>/{predictions.jsonl, manifest.json}
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from openai import BadRequestError

from aslgloss.config import NMM_LABELS, PROMPTS, RESULTS, LLMConfig
from aslgloss.data import load_example_pool
from aslgloss.evaluation import load_gold
from aslgloss.llm import LLMClient

MARCH_PROMPT = PROMPTS / "poc_march_gloss.md"
MARCH_VOCAB = PROMPTS / "poc_march_vocab.json"

# Ported from asl-gen/src/gloss/translator.py: the prototype accepted only uppercase words
# separated by spaces and stripped anything else. It had no JSON layer and no fallback path.
_KEEP = re.compile(r"[^A-Za-z0-9_ ]+")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _file_hash(path: Path) -> str:
    # Newlines normalised to LF first — git checks these files out CRLF on Windows and LF
    # elsewhere, so hashing raw bytes makes the same prompt hash differently per machine and
    # breaks manifest comparability. Same fix as `_prompt_hash` in run_experiment.py.
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()[:12]


def clean_gloss_line(text: str) -> str:
    """Reduce a model reply to one line of uppercase gloss tokens.

    The March prompt asks for "ONLY the gloss sequence as uppercase words separated by spaces"
    and "one line per input sentence", so a multi-line reply keeps the first non-empty line —
    the same reduction `GlossTranslator.translate` performed.
    """
    if not text:
        return ""
    line = next((ln.strip() for ln in text.strip().splitlines() if ln.strip()), "")
    # Its own examples are formatted "ASL Gloss: LIBRARY WHERE"; drop such a label if echoed.
    line = re.sub(r"^(ASL\s*Gloss|Gloss)\s*:\s*", "", line, flags=re.IGNORECASE)
    return " ".join(_KEEP.sub(" ", line).upper().split())


def build_march_messages(text: str, system_template: str, glosses: list[str]) -> tuple[str, str]:
    """(system, user), assembling the prompt the way translator.py did for a cloud provider."""
    system = system_template.replace("{available_glosses}", ", ".join(glosses))
    return system, f'English: "{text}"\nASL Gloss:'


def pick_illustrative(test, gold, n: int) -> list:
    """Choose sentences that make the technique differences VISIBLE, not a random sample.

    The March prompt's distinctive rules are about question order, negation placement, adjective
    order and topic fronting, so the set deliberately covers a wh-question, a yes/no question, a
    conditional, negations, a long multi-clause sentence and ordinary declaratives. These are
    illustrative examples chosen to expose behaviour — NOT a sample, and nothing is scored on
    them, so they must never be quoted as if they were representative statistics.
    """
    buckets: dict[str, list] = {k: [] for k in NMM_LABELS}
    buckets["long"] = []
    buckets["plain"] = []
    per = max(1, n // (len(buckets)))

    for ex in test:
        key = " ".join(ex.text.split())
        g = gold.get(key)
        placed = False
        if g:
            for label in NMM_LABELS:
                if g.get(label) and len(buckets[label]) < per:
                    buckets[label].append(ex)
                    placed = True
                    break
            if placed or any(g.get(lab) for lab in NMM_LABELS):
                continue
        words = len(ex.text.split())
        if words >= 25 and len(buckets["long"]) < per:
            buckets["long"].append(ex)
        elif 6 <= words <= 16 and len(buckets["plain"]) < per:
            buckets["plain"].append(ex)

    out, seen = [], set()
    for key in ("wh_question", "yes_no_question", "conditional", "negation", "long", "plain"):
        for ex in buckets.get(key, []):
            if ex.text not in seen:
                seen.add(ex.text)
                out.append((key, ex))
    return out[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=24,
                    help="how many illustrative sentences to run (default 24). Nothing is scored, "
                         "so this is a readable set, not a statistical sample.")
    ap.add_argument("--provider", default="azure")
    ap.add_argument("--model", default="gpt-5-mini",
                    help="matches this study's conditions so the comparison isolates the method. "
                         "The prototype itself ran gemini-2.0-flash / gpt-4o-mini.")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--nmm-gold", default="data/processed/nmm_gold.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="run one sentence and stop")
    args = ap.parse_args()

    system_template = MARCH_PROMPT.read_text(encoding="utf-8")
    system_template = re.sub(r"<!--.*?-->\s*", "", system_template, flags=re.DOTALL).strip()
    vocab = json.loads(MARCH_VOCAB.read_text(encoding="utf-8"))
    glosses = vocab["glosses"]

    test = load_example_pool(f"{args.data_dir}/test.jsonl")
    gold = load_gold(args.nmm_gold) if Path(args.nmm_gold).exists() else {}
    chosen = pick_illustrative(test, gold, args.n)
    if not chosen:
        raise SystemExit("No sentences selected — check the test set path.")

    llm_cfg = LLMConfig(provider=args.provider, model=args.model,
                        temperature=0.0, max_tokens=512, seed=7, reasoning_effort="minimal")
    llm = LLMClient(**dataclasses.asdict(llm_cfg))

    run_id = f"poc_march_{args.model.replace('/', '-')}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out_dir = RESULTS / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    empty = 0
    skipped = 0
    crash_error = None
    try:
        for i, (bucket, ex) in enumerate(chosen, 1):
            sys_msg, user_msg = build_march_messages(ex.text, system_template, glosses)
            try:
                r = llm.complete(sys_msg, user_msg)
            except BadRequestError as e:
                if "content_filter" in str(e):
                    skipped += 1
                    print(f"  [{i}/{len(chosen)}] SKIPPED (content filter)", flush=True)
                    continue
                raise
            gloss = clean_gloss_line(r.text)
            if not gloss:
                empty += 1
            rows.append({
                "source": ex.text,
                "reference": ex.gloss,
                "hypothesis": gloss,
                "bucket": bucket,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_s": r.latency_s,
                "cost_usd": r.cost_usd,
            })
            print(f"  [{i}/{len(chosen)}] {bucket:16} {gloss[:70]}", flush=True)
            if args.dry_run:
                print("  --dry-run: stopping after one sentence.", flush=True)
                break
    except Exception as e:
        crash_error = f"{type(e).__name__}: {e}"
        raise
    finally:
        (out_dir / "predictions.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
        )
        manifest = {
            "run_id": run_id,
            "kind": "poc_march_replication",
            "what_this_is": (
                "The team's MARCH 2026 prototype method (repo asl-gen, src/gloss/translator.py at "
                "commit 10d58ba, 2026-03-11) run on sentences from this study's held-out test set. "
                "Illustrative output for a technique comparison — NOT scored, NOT a sample. The "
                "March method has no non-manual markers and no JSON layer; do not compare marker "
                "detection against it. Explicitly NOT the May 2026 src/interpreter/ version."
            ),
            "git_sha": _git_sha(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": dataclasses.asdict(llm_cfg),
            "poc_source_commit": "10d58ba152137e03832a2191e40ce8f48790cd98",
            "poc_source_file": "asl-gen/src/gloss/translator.py (_SYSTEM_PROMPT_FULL)",
            "poc_prompt_hash": _file_hash(MARCH_PROMPT),
            "poc_vocab_hash": _file_hash(MARCH_VOCAB),
            "poc_vocab_size": len(glosses),
            "model_note": (
                "gpt-5-mini matches this study's conditions to isolate the method; the prototype "
                "itself ran gemini-2.0-flash or gpt-4o-mini."
            ),
            "scored": False,
            "n": len(rows),
            "empty_outputs": empty,
            "content_filter_skipped": skipped,
            "crash_error": crash_error,
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\n{run_id}: {len(rows)} sentences, {empty} empty -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
