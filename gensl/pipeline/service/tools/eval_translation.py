"""Measure the translation step: plain-English rules, plain rewrite and best-of-several pick.

Two steps, so the slow part runs once and the comparison can be redone offline:

  generate  For every sentence, makes every candidate the pick could use, with the real model, the
            real SignIR check and Bruce's real sign library, and records each one's time:
              base      today's translator (no rules)
              rules     the same with contractions spelled out (only when the rules change something)
              plain     the gloss of a model rewrite (hard sentences only; the rewrite call is timed too)
              drop-not  the first gloss without an added NOT (no model call; only on a negation alarm)
              fix       asked again with the first gloss's problems named (only when it has some)
              sample-N  the same prompt with temperature, seeds 1..N
            Writes candidates.jsonl in a NEW folder (it refuses to overwrite).

  report    Replays the policies offline from candidates.jsonl, exactly as voice/choose.py would pick,
            and writes report.json + report.md: per policy the time per sentence (sum of the model
            calls it would make), how many sentences changed, SignIR alarms, words Bruce cannot sign,
            and, for sentences that have a reference gloss, chrF and BLEU against it.

SignIR helps pick AND is reported, so its numbers flatter the picking policies; chrF/BLEU against
human references (and reading the outputs) are the independent measures. ASLLRP sentences and
their glosses are restricted: keep --out under a gitignored folder (motion-assets/ or private/).

    python tools/eval_translation.py generate --input sents.jsonl --out ../motion-assets/eval/run-01 --samples 2
    python tools/eval_translation.py report --run ../motion-assets/eval/run-01

Input rows: {"id": ..., "text": "...", "gloss": "<reference, optional>", "doc_id": "<optional>"}.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voice.choose import FREE, Candidate, drop_negation, pick, plan_sources, problems_of, unplayable
from voice.gloss_check import _alarms, describe, sanity
from voice.plain import is_hard, rule_rewrite

POLICIES = {
    # name: (use rules, mode, candidates, order, use SignIR when picking)
    "today": (False, "off", 1, [], True),
    "default": (True, "problems", 3, ["drop-not", "fix", "sample"], True),
    "rules": (True, "off", 1, [], True),
    "pick3-problems": (True, "problems", 3, ["plain", "fix", "sample"], True),
    "pick2-problems": (True, "problems", 2, ["plain", "fix", "sample"], True),
    "pick3-problems-samples": (True, "problems", 3, ["sample"], True),
    "pick3-problems-nosignir": (True, "problems", 3, ["plain", "fix", "sample"], False),
    "pick3-always": (True, "always", 3, ["plain", "fix", "sample"], True),
    "plain-always": (True, "always", 2, ["plain"], True),
}


# ----------------------------------------------------------------------------- generate
async def generate(args) -> None:
    from generator import LocalGenerator
    from voice.motion import MotionLibrary
    from voice.signir_client import SignIRClient
    from voice.translate import Translator, clean_gloss

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; give a new folder")
    out.mkdir(parents=True)
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.limit] if args.limit else rows
    gen = LocalGenerator()
    translator = Translator(gen, plain_rules=True)
    signir = SignIRClient()
    library = MotionLibrary()
    playable = (lambda g: library.resolve(g).kind in ("clip", "procedural")) if library.available else None
    meta = {"input": str(args.input), "rows": len(rows), "samples": args.samples, "temperature": args.temperature,
            "model": gen.model, "baseUrl": gen.llm["baseUrl"], "generator": gen.info()["generation"],
            "translator": translator.info(), "signir": signir.available,
            "library": library.info(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)

    async def gloss(doc, text, **kw):
        sentence = {"index": 0, "text": text, **{k: v for k, v in kw.items() if v is not None}}
        t = time.perf_counter()
        rec = await gen.generate(doc, [sentence], 0)
        g = clean_gloss(rec["gloss"])
        outcome = "empty_gloss" if not g else "truncated" if rec["rawLineCount"] > 1 else "ok"
        return {"gloss": g, "outcome": outcome, "latencyS": round(time.perf_counter() - t, 3),
                "unplayableLibrary": rec.get("libraryUnplayable", [])}

    def checked(c: dict, english: str) -> dict:
        c["signir"] = signir.check(english, c["gloss"]) if c["gloss"] else {"status": "unavailable"}
        c["sanity"] = sanity(english, c["gloss"], c["outcome"])
        c["unplayable"] = unplayable(c["gloss"], playable)
        return c

    t_all = time.perf_counter()
    with (out / "candidates.jsonl").open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            text = row["text"].strip()
            doc = str(row.get("doc_id") or row.get("set") or "eval")
            english = text.replace("*", "")
            rec = {"id": row.get("id", i), "doc_id": doc, "text": text, "reference": row.get("gloss"),
                   "set": row.get("set"), "candidates": {}}
            cands = rec["candidates"]
            cands["base"] = checked(await gloss(doc, text), english)
            ruled, changes = rule_rewrite(text)
            rec["rules"] = changes
            if changes:
                cands["rules"] = checked(await gloss(doc, ruled), english)
            first_key = "rules" if changes else "base"
            first = cands[first_key]
            hard = is_hard(english, args.plain_min_words)
            rec["hard"] = hard
            if hard:
                rw = await translator.rewrite(ruled)
                rec["rewrite"] = rw.to_dict()
                if rw.kept:
                    cands["plain"] = checked(await gloss(doc, rw.text), english)
            dn = drop_negation(english, Candidate(first["gloss"], first["outcome"], signir=first["signir"]))
            if dn is not None:
                cands["drop-not"] = checked({"gloss": dn.gloss, "outcome": dn.outcome, "latencyS": 0.0}, english)
            high = _alarms(first["signir"]["checks"], "high") if first["signir"].get("status") == "ok" else {}
            if high or first["sanity"]:
                cands["fix"] = checked(await gloss(doc, ruled, note=describe(first["sanity"], high)), english)
            for s in range(1, args.samples + 1):
                cands[f"sample-{s}"] = checked(await gloss(doc, ruled, temperature=args.temperature, seed=s), english)
            gen.remember(doc, english, cands["base"]["gloss"])   # same context for every policy
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            took = sum(c["latencyS"] for c in cands.values()) + (rec.get("rewrite") or {}).get("latencyS", 0)
            print(f"[{i + 1}/{len(rows)}] {took:5.1f}s  {first['gloss'][:70]}", flush=True)
    meta["finished"], meta["totalS"] = time.strftime("%Y-%m-%dT%H:%M:%S"), round(time.perf_counter() - t_all, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    signir.close()


# ----------------------------------------------------------------------------- replay a policy
def _cand(key: str, c: dict, english: str, use_signir: bool) -> Candidate:
    return Candidate(c["gloss"], c["outcome"], key, english, c["latencyS"],
                     signir=c["signir"] if use_signir else {"status": "unavailable"},
                     sanity=c["sanity"], unplayable=c["unplayable"])


def replay(rec: dict, policy: tuple, unplayable_trigger: int = 2) -> tuple[str, str, float, int]:
    """(gloss, picked source, seconds of model time, model calls) for one sentence under one policy."""
    rules, mode, n, order, use_signir = policy
    cands = rec["candidates"]
    first_key = "rules" if rules and "rules" in cands else "base"
    english = rec["text"].replace("*", "")
    first = _cand("first", cands[first_key], english, use_signir)
    seconds, calls = first.latency_s, 1
    pool = [first]
    full = Candidate(first.gloss, first.outcome, signir=cands[first_key]["signir"], sanity=first.sanity,
                     unplayable=first.unplayable)
    triggered = problems_of(full if use_signir else first, unplayable_trigger)
    if mode == "always" or (mode == "problems" and triggered):
        sources = plan_sources(n, order, rec.get("hard") or [])
        samples = iter(k for k in sorted(cands) if k.startswith("sample-"))
        queue = list(sources)
        while queue:
            s = queue.pop(0)
            key = next(samples, None) if s.startswith("sample") else s
            if s == "plain" and rec.get("rewrite"):
                seconds += rec["rewrite"].get("latencyS", 0)
                calls += 1
            if key is None:
                continue
            if key not in cands and s in FREE:
                continue
            if key not in cands:          # plain rejected or nothing to fix: a sample takes the slot
                queue.append("sample")
                continue
            c = _cand(key, cands[key], english, use_signir)
            seconds += c.latency_s
            calls += 0 if s in FREE else 1
            pool.append(c)
    best = pick(pool)
    return best.gloss, best.source, seconds, calls


# ----------------------------------------------------------------------------- metrics
def _metrics():
    try:
        import sacrebleu
        return (lambda h, r: sacrebleu.corpus_chrf(h, [r]).score,
                lambda h, r: sacrebleu.corpus_bleu(h, [r], tokenize="none").score)
    except ImportError:
        return chrf, None


def _ngrams(s: str, n: int) -> Counter:
    s = s.replace(" ", "")
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hyps: list[str], refs: list[str], n_max: int = 6, beta: float = 2.0) -> float:
    """Corpus chrF (character 1..6-grams, beta 2), used when sacrebleu is not installed."""
    match, hyp_total, ref_total = [0] * n_max, [0] * n_max, [0] * n_max
    for h, r in zip(hyps, refs):
        for n in range(1, n_max + 1):
            hn, rn = _ngrams(h, n), _ngrams(r, n)
            match[n - 1] += sum((hn & rn).values())
            hyp_total[n - 1] += sum(hn.values())
            ref_total[n - 1] += sum(rn.values())
    scores = []
    for m, ht, rt in zip(match, hyp_total, ref_total):
        p, r = (m / ht if ht else 0.0), (m / rt if rt else 0.0)
        scores.append((1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0)
    return 100 * sum(scores) / n_max


def normalise(gloss: str) -> str:
    """Light notation clean-up so chrF/BLEU compare words, not annotation marks."""
    out = []
    for t in gloss.split():
        t = re.sub(r"^\(2h\)", "", t)
        t = re.sub(r"^(fs-|ns-|#)", "", t, flags=re.IGNORECASE)
        t = re.sub(r"^\w+:(\w[\w'-]*):\w+$", r"\1", t)
        t = re.sub(r"[?!.,\"]", "", t).upper()
        if t:
            out.append(t)
    return " ".join(out)


def bootstrap(a: list[float], b: list[float], n: int = 2000, seed: int = 7) -> float:
    """Share of resamples in which mean(b) > mean(a) (paired)."""
    import random
    rng = random.Random(seed)
    idx = range(len(a))
    wins = 0
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        wins += sum(b[i] - a[i] for i in s) > 0
    return wins / n


def report(args) -> None:
    run = Path(args.run)
    recs = [json.loads(line) for line in (run / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if line]
    chrf_fn, bleu_fn = _metrics()
    out, per_sentence = {}, {}
    for name, policy in POLICIES.items():
        rows = [(r, *replay(r, policy, args.unplayable_trigger)) for r in recs]
        per_sentence[name] = rows
        n = len(rows)
        cands = []
        for r, gloss, source, _, _ in rows:
            c = next((v for v in r["candidates"].values() if v["gloss"] == gloss), None)
            cands.append(c)
        secs = [s for *_, s, _ in rows]
        calls = [c for *_, c in rows]
        highs = lows = alarmed = 0
        for c in cands:
            checks = (c["signir"].get("checks") or {}) if c["signir"].get("status") == "ok" else {}
            h = sum(1 for v in checks.values() if v.get("status") in ("MISMATCH", "MISSING") and v.get("confidence") == "high")
            low = sum(1 for v in checks.values() if v.get("status") in ("MISMATCH", "MISSING") and v.get("confidence") != "high")
            highs, lows, alarmed = highs + h, lows + low, alarmed + bool(h or low)
        refd = [(normalise(g), normalise(r["reference"])) for r, g, *_ in rows if r.get("reference")]
        o = {"sentences": n,
             "secondsMean": round(statistics.mean(secs), 2), "secondsMedian": round(statistics.median(secs), 2),
             "secondsP90": round(sorted(secs)[max(0, math.ceil(0.9 * n) - 1)], 2),
             "callsMean": round(statistics.mean(calls), 2),
             "changedFromToday": sum(1 for (r, g, *_), (_, g0, *_) in zip(rows, per_sentence["today"]) if g != g0),
             "sentencesWithAlarm": alarmed, "highAlarms": highs, "lowAlarms": lows,
             "sanityProblems": sum(len(c["sanity"]) for c in cands),
             "unplayablePerSentence": round(statistics.mean(len(c["unplayable"]) for c in cands), 2),
             "picked": dict(Counter(s for _, _, s, _, _ in rows))}
        if refd:
            h, rf = [a for a, _ in refd], [b for _, b in refd]
            o["withReference"] = len(refd)
            o["chrF"] = round(chrf_fn(h, rf), 2)
            if bleu_fn:
                o["BLEU"] = round(bleu_fn(h, rf), 2)
        out[name] = o
    # paired comparison of sentence chrF against today's translator, on sentences with references
    if any(r.get("reference") for r in recs):
        base = [chrf([normalise(g)], [normalise(r["reference"])]) for r, g, *_ in per_sentence["today"] if r.get("reference")]
        for name in POLICIES:
            other = [chrf([normalise(g)], [normalise(r["reference"])]) for r, g, *_ in per_sentence[name] if r.get("reference")]
            out[name]["sentenceChrFDelta"] = round(statistics.mean(o - b for o, b in zip(other, base)), 2)
            out[name]["bootstrapBetterThanToday"] = round(bootstrap(base, other), 3)
        oracle = []
        for r in recs:
            if r.get("reference"):
                oracle.append(max(chrf([normalise(c["gloss"])], [normalise(r["reference"])]) for c in r["candidates"].values()))
        out["_oracle"] = {"sentenceChrFMean": round(statistics.mean(oracle), 2),
                          "todaySentenceChrFMean": round(statistics.mean(base), 2)}
    rewrites = [r["rewrite"] for r in recs if r.get("rewrite")]
    out["_rewrite"] = {"hardSentences": sum(1 for r in recs if r.get("hard")), "asked": len(rewrites),
                       "kept": sum(1 for w in rewrites if w["kept"]),
                       "rejected": dict(Counter(p.split(" (")[0].split(":")[0] for w in rewrites for p in w["rejected"])),
                       "rewriteSecondsMean": round(statistics.mean(w.get("latencyS", 0) for w in rewrites), 2) if rewrites else None}
    out["_rules"] = {"sentencesChanged": sum(1 for r in recs if r.get("rules"))}
    (run / "report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = ["| policy | s/sentence (median, p90) | calls | changed | alarmed sentences | high alarms | sanity | unplayable/sent | chrF | BLEU | d chrF/sent | P(better) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in POLICIES:
        o = out[name]
        lines.append(f"| {name} | {o['secondsMedian']}, {o['secondsP90']} | {o['callsMean']} | {o['changedFromToday']} | "
                     f"{o['sentencesWithAlarm']} | {o['highAlarms']} | {o['sanityProblems']} | {o['unplayablePerSentence']} | "
                     f"{o.get('chrF', '')} | {o.get('BLEU', '')} | {o.get('sentenceChrFDelta', '')} | {o.get('bootstrapBetterThanToday', '')} |")
    (run / "report.md").write_text("\n".join(lines) + "\n\n```\n" + json.dumps({k: v for k, v in out.items() if k.startswith("_")}, indent=2) + "\n```\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("_")}, indent=2))
    if args.dump:
        with (run / "side_by_side.md").open("w", encoding="utf-8") as f:
            for i, r in enumerate(recs):
                f.write(f"### {r['id']}  {r['text']}\n")
                if r.get("reference"):
                    f.write(f"- reference: {r['reference']}\n")
                if r.get("rewrite"):
                    f.write(f"- rewrite ({'kept' if r['rewrite']['kept'] else 'rejected: ' + '; '.join(r['rewrite']['rejected'])}): {r['rewrite']['model']}\n")
                for k, c in r["candidates"].items():
                    st = {kk: v.get("status") for kk, v in (c["signir"].get("checks") or {}).items()}
                    bad = [kk for kk, v in st.items() if v in ("MISMATCH", "MISSING")]
                    f.write(f"- {k}: `{c['gloss']}`  {c['latencyS']}s  alarms={bad} sanity={c['sanity']} unplayable={c['unplayable']}\n")
                f.write(f"- picked (pick3-problems): {per_sentence['pick3-problems'][i][2]}\n\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--input", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--samples", type=int, default=2)
    g.add_argument("--temperature", type=float, default=0.7)
    g.add_argument("--plain-min-words", type=int, default=14)
    r = sub.add_parser("report")
    r.add_argument("--run", required=True)
    r.add_argument("--unplayable-trigger", type=int, default=2)
    r.add_argument("--dump", action="store_true", help="also write side_by_side.md (contains the sentences)")
    a = p.parse_args()
    if a.cmd == "generate":
        asyncio.run(generate(a))
    else:
        report(a)


if __name__ == "__main__":
    main()
