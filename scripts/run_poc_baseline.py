"""Run the team's EARLIER GenASL prototype method on this study's held-out test set.

Why this exists
---------------
Before this independent study began, a member of this team built a prototype (repo `asl-gen`,
"GenASL") that turned English into ASL gloss to drive a 3D avatar. It was written without
knowledge of Zhang et al. (CHI 2025) and — crucially — it was never evaluated: it has no
reference corpus, no held-out split, no score, and no run manifest. Its saved outputs
(`logs/render_plan_*.json`) contain no gloss sequences at all, only clip/caption decisions.

This script makes the prototype's *method* measurable for the first time by running it, verbatim,
through this repository's evaluation machinery: same held-out sentences, same model, same
manifest discipline. It exists to answer the professor's question "what did you learn between the
prototype and now?" with evidence rather than assertion.

What is reproduced faithfully
-----------------------------
* The prototype's system prompt      -> prompts/poc_genasl_gloss.md  (verbatim, hashed)
* Its six static few-shot examples   -> prompts/poc_genasl_shots.json (verbatim, hashed)
* Its user-message assembly          -> `build_poc_messages` below (few-shots folded inline as
                                        "Example N" blocks, exactly as asl-gen did)
* Its output parsing, including the  -> `extract_json_object` / `fallback_signs`, ported from
  uppercase-English FALLBACK path       asl-gen/src/interpreter/planner.py
* Its own documented NMM thresholds  -> POC_NMM_THRESHOLDS below, lifted from the prompt's
                                        "Hard rules" so no threshold is invented by us

What CANNOT be reproduced (report this, do not bury it)
-------------------------------------------------------
The prototype was an audio-driven pipeline: its prompt requires speaker emotion, speaking rate,
and an end-of-turn pause flag, all produced by an upstream Whisper/librosa stage. Our test set is
text only, so those fields are pinned to neutral placeholders (see NEUTRAL_PROSODY). The
prototype is therefore run in a condition it was not designed for. That is itself a finding — the
method could not be evaluated on a text benchmark without being modified — and it is stated in
docs/poc_vs_research_comparison.md rather than treated as a footnote.

Honesty guard
-------------
This script deliberately does NOT compute BLEU against ASLG-PC12. Those references are
rule-generated from POS-tagged English, so "uppercase the English words in order" scores well and
genuine ASL restructuring (topic-comment order, <=12 tokens, no X-/DESC- notation) scores badly.
The prototype would score best exactly when its JSON parsing FAILED and worst when it worked as
designed. Scoring it that way would be an anti-correlated, misleading number. The defensible
quantitative comparison is on the four non-manual markers, where both systems predict the same
four booleans against the same human-adjudicated gold labels; that is what
scripts/build_poc_comparison.py reports.

Usage
-----
    python scripts/run_poc_baseline.py --n 369 --max-cost-usd 2.0 --dry-run   # price it first
    python scripts/run_poc_baseline.py --n 369 --max-cost-usd 2.0

Output: results/poc_genasl_<model>_<timestamp>/{predictions.jsonl, manifest.json}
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

from aslgloss.config import PROMPTS, RESULTS, LLMConfig
from aslgloss.data import load_example_pool
from aslgloss.llm import PRICING, BudgetExceeded, BudgetGuard, LLMClient
from aslgloss.llm.client import PROVIDERS

POC_SYSTEM_PROMPT = PROMPTS / "poc_genasl_gloss.md"
POC_SHOTS = PROMPTS / "poc_genasl_shots.json"

# Placeholders for the audio-derived fields the prototype's prompt requires and a text-only
# benchmark cannot supply. Held constant across every sentence so they add no signal either way.
NEUTRAL_PROSODY = {
    "emotion": "neutral",
    "emotion_intensity": 0.0,
    "speaking_rate_wps": 2.5,   # a nominal conversational rate
    "ended_with_pause": True,
}

# The prototype's OWN thresholds, quoted from its prompt's "Hard rules" section. We do not pick
# these; picking them ourselves would let us tune the prototype's score after seeing the gold
# labels. `conditional` is absent by construction: the prototype has no conditional marker at
# all, so it scores recall 0 on that label. That is a real capability gap, honestly measured.
POC_NMM_THRESHOLDS = {
    "yes_no_question": lambda n: n["brow_raise"] > 0.6,
    "wh_question": lambda n: n["eye_squint"] > 0.4 and n["brow_raise"] > 0.3,
    "negation": lambda n: n["head_shake"] > 0.5,
    "conditional": lambda n: False,  # not modelled by the prototype
}

_NMM_KEYS = (
    "brow_raise", "head_tilt_left", "head_tilt_right",
    "head_nod", "head_shake", "mouth_open", "eye_squint",
)

# Ported verbatim from asl-gen/src/interpreter/planner.py.
_GLOSS_OK = re.compile(r"^[A-Z0-9_]+$")
_WORD_TO_GLOSS = re.compile(r"[^A-Za-z0-9_]+")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


# --------------------------------------------------------------------------------------
# Parsing — ported from asl-gen/src/interpreter/planner.py so the prototype's real failure
# modes (and its uppercase-English fallback) are reproduced, not silently improved upon.
# --------------------------------------------------------------------------------------

def _strip_fences(text: str) -> str:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_json_object(text: str) -> dict | None:
    """Pull the first ``{...}`` block out of ``text``; return None if invalid."""
    if not text:
        return None
    cleaned = _strip_fences(text)
    try:
        loaded = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return None
        try:
            loaded = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return loaded if isinstance(loaded, dict) else None


def _normalize_gloss(token) -> str | None:
    if not isinstance(token, str):
        return None
    candidate = _WORD_TO_GLOSS.sub("", token.strip().upper())
    if not candidate or not _GLOSS_OK.match(candidate):
        return None
    return candidate


def clean_sign_list(items) -> list[str]:
    if not isinstance(items, list):
        return []
    return [g for it in items if (g := _normalize_gloss(it)) is not None]


def clean_nmm_intent(intent) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(intent, dict):
        intent = {}
    for key in _NMM_KEYS:
        try:
            val = float(intent.get(key, 0.0))
        except (TypeError, ValueError):
            val = 0.0
        out[key] = max(0.0, min(1.0, val))
    return out


def fallback_signs(text: str) -> list[str]:
    """The prototype's fallback when JSON parsing fails: the input text, uppercased.

    Instrumented and counted in the manifest. On an ASLG-PC12-style reference this fallback
    scores BETTER than the prototype working correctly, which is precisely why no BLEU number
    is reported here — see the module docstring.
    """
    return clean_sign_list(text.split())[:12]


# --------------------------------------------------------------------------------------
# Prompt assembly — mirrors asl-gen/src/interpreter/prompt.py build_user_prompt/build_messages
# --------------------------------------------------------------------------------------

def build_poc_user_prompt(text: str) -> str:
    p = NEUTRAL_PROSODY
    lines = [
        f"Text: {text!r}",
        f"Emotion: {p['emotion']} ({p['emotion_intensity']:.2f})",
        f"Speaking rate (wps): {p['speaking_rate_wps']:.2f}",
        f"Ended with pause: {str(p['ended_with_pause']).lower()}",
        # asl-gen's config.yaml sets include_role_shifts and include_classifiers to true.
        "Flags: role_shifts:allowed, classifiers:allowed",
        "",
        "Respond with one JSON object only.",
    ]
    return "\n".join(lines)


def build_poc_messages(text: str, system: str, shots: list[dict]) -> tuple[str, str]:
    """Return (system, user) with the few-shots folded inline, as the prototype did."""
    blocks = ["Few-shot examples (do not echo back):"]
    for i, ex in enumerate(shots, start=1):
        blocks.append(f"--- Example {i} input ---\n{ex['user']}")
        blocks.append(f"--- Example {i} output ---\n{ex['assistant']}")
    blocks.append("--- Now you ---")
    blocks.append(build_poc_user_prompt(text))
    return system, "\n".join(blocks)


def derive_nmm(nmm_intent: dict[str, float]) -> dict[str, bool]:
    """Threshold the prototype's continuous NMM intensities using ITS OWN documented rules."""
    return {label: bool(fn(nmm_intent)) for label, fn in POC_NMM_THRESHOLDS.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=369,
                    help="test sentences to run (default 369, matching nmm_gold.jsonl and the "
                         "baseline_az condition this is compared against)")
    ap.add_argument("--provider", default="azure",
                    help="LLM provider (default azure, matching the *_az conditions)")
    ap.add_argument("--model", default="gpt-5-mini",
                    help="model/deployment (default gpt-5-mini — MUST match the condition this "
                         "is compared against, or a model change confounds the method change)")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--max-cost-usd", type=float, default=0.0,
                    help="hard spend cap; 0 disables. Defaults to 0 because gpt-5-mini has no "
                         "PRICING entry (see aslgloss.llm.client.PRICING) — a cap on an unpriced "
                         "model would score every call $0.00 and never trip, which is worse than "
                         "no cap. Same guard as scripts/run_experiment.py.")
    ap.add_argument("--max-rpm", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="price the run from one sentence, print the projection, and exit")
    args = ap.parse_args()

    system = POC_SYSTEM_PROMPT.read_text(encoding="utf-8")
    # Strip the provenance HTML comment so the model sees only the prototype's own wording.
    system = re.sub(r"<!--.*?-->\s*", "", system, flags=re.DOTALL).strip()
    shots = json.loads(POC_SHOTS.read_text(encoding="utf-8"))["examples"]

    test = load_example_pool(f"{args.data_dir}/test.jsonl")[: args.n]

    # temperature 0.2 is the prototype's own setting (asl-gen config.yaml interpreter.temperature);
    # it is RECORDED but IGNORED by gpt-5-mini, which accepts only 1.0 — same caveat as every
    # other *_az run in results/. max_tokens is left at this repo's 512 rather than the
    # prototype's 400 deliberately: a truncated response would parse-fail and inflate
    # `fallback_count`, and that count is a headline honesty metric here, so our harness must
    # not manufacture fallbacks the prototype's own budget would not have caused.
    llm_cfg = LLMConfig(provider=args.provider, model=args.model,
                        temperature=0.2, max_tokens=512, seed=7, reasoning_effort="minimal")

    if args.max_cost_usd and not PROVIDERS[args.provider].local and args.model not in PRICING:
        raise SystemExit(
            f"--max-cost-usd {args.max_cost_usd} was requested, but {args.model!r} has no PRICING "
            f"entry, so every call would record $0.00 and the cap could never trigger. Add rates "
            f"to aslgloss.llm.client.PRICING, or drop the flag to run uncapped and unmetered."
        )

    llm = LLMClient(**dataclasses.asdict(llm_cfg), max_rpm=args.max_rpm)

    run_id = f"poc_genasl_{args.model.replace('/', '-')}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out_dir = RESULTS / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    budget = BudgetGuard(max_usd=args.max_cost_usd)
    rows: list[dict] = []
    fallback_count = 0
    retry_count = 0
    content_filter_skipped = 0
    budget_stopped = None
    crash_error = None
    priced = False

    try:
        for i, ex in enumerate(test, 1):
            sys_msg, user_msg = build_poc_messages(ex.text, system, shots)
            cost = 0.0
            prompt_tokens = completion_tokens = 0
            latency = 0.0
            parsed = None
            used_fallback = False
            fallback_reason = ""

            try:
                r = llm.complete(sys_msg, user_msg)
                cost += r.cost_usd
                prompt_tokens += r.prompt_tokens
                completion_tokens += r.completion_tokens
                latency += r.latency_s
                parsed = extract_json_object(r.text)

                if parsed is None:
                    # The prototype retried exactly once with a reminder before falling back.
                    retry_count += 1
                    r2 = llm.complete(
                        sys_msg,
                        user_msg + "\n\nReminder: respond with ONE JSON object only.",
                    )
                    cost += r2.cost_usd
                    prompt_tokens += r2.prompt_tokens
                    completion_tokens += r2.completion_tokens
                    latency += r2.latency_s
                    parsed = extract_json_object(r2.text)
                    if parsed is None:
                        used_fallback, fallback_reason = True, "LLM parse failed"
            except BadRequestError as e:
                if "content_filter" in str(e):
                    content_filter_skipped += 1
                    print(f"  [{i}/{len(test)}] SKIPPED (content filter): {ex.text[:70]!r}")
                    continue
                raise
            except Exception as e:  # network / quota — the prototype fell back here too
                used_fallback, fallback_reason = True, f"LLM call failed: {type(e).__name__}"

            if used_fallback:
                fallback_count += 1
                signs = fallback_signs(ex.text)
                nmm_intent = clean_nmm_intent({})
                topic_comment: list[str] = []
                notes = f"fallback: {fallback_reason}"
            else:
                signs = clean_sign_list(parsed.get("sign_sequence", []))[:12]
                nmm_intent = clean_nmm_intent(parsed.get("nmm_intent", {}))
                tc = parsed.get("topic_comment", [])
                topic_comment = [str(x).strip() for x in tc if str(x).strip()] \
                    if isinstance(tc, list) else []
                notes = str(parsed.get("notes", "") or "").strip()

            rows.append({
                "source": ex.text,
                "reference": ex.gloss,
                # Space-joined so the field is shape-compatible with our own runs' predictions.
                # It is NOT scored with BLEU here — see the module docstring.
                "hypothesis": " ".join(signs),
                "nmm": derive_nmm(nmm_intent),
                "nmm_intent": nmm_intent,
                "topic_comment": topic_comment,
                "notes": notes,
                "used_fallback": used_fallback,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_s": latency,
                "cost_usd": cost,
                "n_shots": len(shots),
            })

            if not priced:
                priced = True
                budget.add(cost)
                remaining = len(test) - i
                print(f"  1 sentence cost ${budget.spent_usd:.4f} -> projected "
                      f"${budget.project(remaining):.2f} for {len(test)} "
                      f"(cap ${args.max_cost_usd:.2f})")
                if args.dry_run:
                    print("  --dry-run: stopping before the remaining sentences.")
                    budget_stopped = "dry_run"
                    break
                if (warning := budget.check_projection(remaining)):
                    print(f"  ABORT: {warning}")
                    budget_stopped = "projection_over_cap"
                    break
                continue

            try:
                budget.add(cost)
            except BudgetExceeded as e:
                print(f"  ABORT: {e}")
                budget_stopped = "cap_exceeded"
                break

            if i % 25 == 0:
                print(f"  {i}/{len(test)}  cost ${budget.spent_usd:.3f}  "
                      f"fallbacks {fallback_count}")
    except Exception as e:
        crash_error = f"{type(e).__name__}: {e}"
        budget_stopped = budget_stopped or f"exception: {crash_error}"
        raise
    finally:
        (out_dir / "predictions.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
        )
        manifest = {
            "run_id": run_id,
            "kind": "poc_replication",
            "what_this_is": (
                "The team's pre-study GenASL prototype method (repo asl-gen), run verbatim on "
                "this study's held-out test set. Audio-derived prompt fields are pinned to "
                "neutral placeholders (the prototype cannot be run faithfully on text-only "
                "input). NOT BLEU-scored: ASLG-PC12 references are rule-generated from English, "
                "so the prototype's fallback would outscore its correct behaviour."
            ),
            "git_sha": _git_sha(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": dataclasses.asdict(llm_cfg),
            "dataset": "aslg_pc12",
            "n_requested": args.n,
            "n": len(rows),
            "poc_system_prompt_hash": _file_hash(POC_SYSTEM_PROMPT),
            "poc_shots_hash": _file_hash(POC_SHOTS),
            "poc_prompt_version": "v1",
            "poc_source_repo": "asl-gen (src/interpreter/{prompt,planner}.py)",
            "neutral_prosody": NEUTRAL_PROSODY,
            "nmm_thresholds": "prototype's own, from its prompt's Hard rules; conditional unmodelled",
            # Contamination guard: every fallback row is uppercased English, not a real plan.
            "fallback_count": fallback_count,
            "fallback_rate": round(fallback_count / len(rows), 4) if rows else None,
            "json_retry_count": retry_count,
            "content_filter_skipped": content_filter_skipped,
            "budget_stopped": budget_stopped,
            "crash_error": crash_error,
            "max_cost_usd": args.max_cost_usd,
            "total_cost_usd": sum(r["cost_usd"] for r in rows),
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\n{run_id}: {len(rows)} rows, {fallback_count} fallbacks "
              f"({manifest['fallback_rate']}), ${manifest['total_cost_usd']:.3f} -> {out_dir}"
              + (f"  [CRASHED: {crash_error}]" if crash_error else ""))


if __name__ == "__main__":
    main()
