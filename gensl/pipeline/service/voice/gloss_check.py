"""Check the gloss before the avatar signs it (combined-pipeline plan, 2026-12-06).

Order, for every sentence:
  1. a cheap sanity check of the translator's output (empty, cut off, a sign repeated over and over,
     far more signs than the English has words);
  2. SignIR's rule check of meaning (people/things, action, negation, numbers, roles), run out of
     process because SignIR is GPL-3.0;
  3. only when SignIR raises a high-confidence alarm, or the sanity check fails, the translator is
     asked once more with the problem named. The new gloss is checked again and kept only if it
     fixes something and makes nothing worse, by SignIR and by the sanity check (SignIR is not the
     only judge of the fix).

The verdict is "match" only when SignIR assessed something and every assessed fact matched. A check
that could not tell is "unknown", never shown as verified; SignIR not running is "unchecked".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .align import norm_token

ALARMS = ("MISMATCH", "MISSING")
RANK = {"MATCH": 0, "UNKNOWN": 1, "MISSING": 2, "MISMATCH": 2}
MAX_REPEAT = 3                # the same sign this many times in a row looks like a model loop
MAX_SIGNS_PER_WORD = 2.5      # more signs than this per English word looks like runaway output


def sanity(english: str, gloss: str, outcome: str = "ok") -> list[str]:
    """Problems a reader can see without any language knowledge. Empty list: looks sane."""
    problems = []
    tokens = [norm_token(t) for t in gloss.split()]
    tokens = [t for t in tokens if t]
    words = [w for w in re.findall(r"[A-Za-z0-9']+", english)]
    if not tokens:
        problems.append("empty gloss")
    if outcome == "truncated":
        problems.append("the model wrote more than one line; only the first was kept")
    run = 1
    for a, b in zip(tokens, tokens[1:]):
        run = run + 1 if a == b else 1
        if run >= MAX_REPEAT:
            problems.append(f"{a} repeated {run} times in a row")
            break
    if words and len(tokens) > MAX_SIGNS_PER_WORD * len(words) + 2:
        problems.append(f"{len(tokens)} signs for {len(words)} English words")
    return problems


def _alarms(checks: dict, confidence: str | None = None) -> dict[str, dict]:
    return {k: v for k, v in checks.items()
            if v.get("status") in ALARMS and (confidence is None or v.get("confidence") == confidence)}


def verdict(signir: dict) -> str:
    if signir.get("status") != "ok":
        return "unchecked"
    statuses = [v.get("status") for v in signir["checks"].values()]
    if any(s in ALARMS for s in statuses):
        return "alarm"
    if any(s == "MATCH" for s in statuses):
        return "match"
    return "unknown"


def _worse(before: dict, after: dict) -> list[str]:
    """Checks whose status got worse from `before` to `after` (MATCH -> UNKNOWN, UNKNOWN -> alarm...)."""
    return [k for k, v in after.items()
            if RANK.get(v.get("status"), 1) > RANK.get(before.get(k, {}).get("status"), 1)]


def _noise(old: str, new: str) -> list[str]:
    """What a retry added that no meaning check asked for: extra points (IX-, POSS-) and a much longer gloss.
    Measured: asked to fix a count, the model added two stray IX-1P-PL points ("I have three dogs and two cats")."""
    count = lambda g: sum(1 for t in g.split() if norm_token(t).startswith(("IX", "POSS")))
    old_n, new_n = len([t for t in old.split() if norm_token(t)]), len([t for t in new.split() if norm_token(t)])
    out = []
    if count(new) > count(old):
        out.append(f"added {count(new) - count(old)} pointing sign(s)")
    if new_n > max(old_n + 2, 1.5 * old_n):
        out.append(f"grew from {old_n} to {new_n} signs")
    return out


def describe(problems: list[str], alarms: dict[str, dict]) -> str:
    """The note sent to the translator for its one retry."""
    lines = [f"- {p}" for p in problems]
    for name, a in alarms.items():
        eng, gl = a.get("english_value"), a.get("gloss_value")
        detail = f" (English: {eng}; gloss: {gl})" if eng is not None or gl is not None else ""
        lines.append(f"- {name}: {a.get('reason', a.get('status'))}{detail}")
    return ("A meaning check of your previous gloss for this sentence found these problems:\n" + "\n".join(lines) +
            "\nWrite the gloss again so that it keeps the full meaning of the English. Output only the gloss.")


@dataclass
class Review:
    gloss: str                                 # the gloss to sign
    verdict: str                               # match | unknown | alarm | unchecked
    sanity: list[str]
    signir: dict
    retry: dict | None = None                  # what the one retry produced and whether it was kept
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "sanity": self.sanity, "signir": self.signir, "retry": self.retry,
                "notes": self.notes}


async def review(english: str, gloss: str, outcome: str, signir, retranslate=None, to_thread=None) -> Review:
    """Sanity check, SignIR check and at most one retry.

    `signir`: a SignIRClient (or None). `retranslate(note) -> (gloss, outcome)`: asks the translator again,
    or None to never retry. `to_thread`: runs blocking SignIR calls off the event loop (asyncio.to_thread)."""
    import asyncio
    to_thread = to_thread or asyncio.to_thread
    english = english.replace("*", "")

    async def check(g: str) -> dict:
        if signir is None:
            return {"status": "unavailable", "reason": "SignIR client not configured"}
        return await to_thread(signir.check, english, g)

    problems = sanity(english, gloss, outcome)
    result = await check(gloss) if gloss else {"status": "unavailable", "reason": "empty gloss"}
    rv = Review(gloss, verdict(result), problems, result)
    high = _alarms(result["checks"], "high") if result.get("status") == "ok" else {}
    if retranslate is None or not (high or problems):
        return rv
    new_gloss, new_outcome = await retranslate(describe(problems, high))
    new_problems = sanity(english, new_gloss, new_outcome)
    new_result = await check(new_gloss) if new_gloss else {"status": "unavailable", "reason": "empty gloss"}
    worse = _worse(result["checks"], new_result["checks"]) \
        if result.get("status") == "ok" and new_result.get("status") == "ok" else []
    new_high = _alarms(new_result["checks"], "high") if new_result.get("status") == "ok" else {}
    fixed_alarm = len(new_high) < len(high)
    fixed_sanity = len(new_problems) < len(problems)
    # SignIR is not the only judge: the retry must also pass the sanity check no worse than before and add
    # nothing nobody asked for.
    noise = _noise(gloss, new_gloss) if new_gloss else []
    keep = bool(new_gloss) and not worse and not noise and len(new_problems) <= len(problems) and \
        (fixed_alarm or fixed_sanity)
    rv.retry = {"gloss": new_gloss, "sanity": new_problems, "signir": new_result, "kept": keep,
                "worse": worse, "added": noise, "reason": "fixed without making anything worse" if keep else
                ("made " + ", ".join(worse) + " worse" if worse else
                 "; ".join(noise) if noise else "did not fix the problem")}
    if keep:
        rv.gloss, rv.sanity, rv.signir, rv.verdict = new_gloss, new_problems, new_result, verdict(new_result)
        rv.notes.append("gloss replaced by the checked retry")
    return rv
