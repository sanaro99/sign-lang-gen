"""Replay a local video's audio through the real v1 pipeline in real time (task 2.6).

Uses the in-process service with Parakeet and the local Gemma model, sends
250 ms chunks at playback pace, and reports per-stage latency. Writes
numbers only to --out; prints a few example plans to the console.

    python tools/live_replay.py --wav talk.mp4 --seconds 90 --out bench/latency.json

With --captions cues.json ({"kind": "asr"|"manual", "cues": [...]}, as the extension sends them), the captions are
first sent for preparation and the stream follows that job: each sentence's gloss is made ahead from the
captions, and the audio only shapes how it is signed. --captions-from plans.json builds manual cues from the
English and times of an earlier run's --save-plans, which is handy for a clip that has no captions.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def decode(path: Path) -> np.ndarray:
    """Any audio or video file, as 16 kHz mono int16."""
    import av
    out = []
    with av.open(str(path)) as c:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for frame in c.decode(c.streams.audio[0]):
            for f in resampler.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.int16)


import config  # noqa: E402
ORIGIN = config.load()["extensionOrigin"] or "chrome-extension://" + "a" * 32


async def main(args) -> None:
    from app import create_app
    source = args.wav
    pcm = decode(source)[: int(args.seconds * 16000)]
    app = create_app(allowed_origin=ORIGIN, rehearsal_dir=ROOT / "rehearsal", warm=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8787",
                                 headers={"Origin": ORIGIN}, timeout=300) as c:
        async with app.router.lifespan_context(app):
            info = (await c.get("/v1/info")).json()
            print("recogniser:", info["recogniser"], flush=True)
            t_warm = time.perf_counter()
            while not (await c.get("/health")).json()["modelsWarm"]:
                await asyncio.sleep(0.5)
            print(f"models warm after {time.perf_counter() - t_warm:.1f}s", flush=True)
            key = f"replay-{Path(source).stem}"
            opened = {"videoKey": key}
            caps = _captions(args)
            if caps:
                r = await c.post("/v1/prepare", json={"videoKey": key, "videoId": "replay00000", "keepRehearsal": False,
                                                       "fromMs": 0, "captions": caps})
                assert r.status_code == 201, r.text
                job = r.json()["jobId"]
                opened["prepareJobId"] = job
                print(f"captions sent: {len(caps['cues'])} cues", flush=True)
                if args.wait_prepared:      # the viewer waited (or the video was paused) until all of it was ready
                    for _ in range(1200):
                        st = (await c.post(f"/v1/prepare/{job}/status", json={"after": 0, "positionMs": 0})).json()["status"]
                        if st["phase"] in ("complete", "failed"):
                            break
                        await asyncio.sleep(0.5)
                    print(f"preparation {st['phase']}: {st['finished']}/{st['total']} sentences", flush=True)
            sid = (await c.post("/v1/streams", json=opened)).json()["streamId"]
            t0 = time.perf_counter()
            for i in range(0, len(pcm), 4000):
                part = pcm[i:i + 4000]
                v0 = i / 16
                body = {"seq": i // 4000, "videoStartMs": v0, "videoEndMs": v0 + len(part) / 16, "sampleRate": 16000,
                        "pcm16": base64.b64encode(part.astype("<i2").tobytes()).decode()}
                r = await c.post(f"/v1/streams/{sid}/audio", json=body)
                assert r.status_code == 204, r.text
                due = t0 + (i + len(part)) / 16000 / args.speed
                await asyncio.sleep(max(0.0, due - time.perf_counter()))
            # Silence so the final utterance closes, then wait for the queue to drain.
            for k in range(4):
                v0 = len(pcm) / 16 + k * 250
                body = {"seq": 10_000 + k, "videoStartMs": v0, "videoEndMs": v0 + 250, "sampleRate": 16000,
                        "pcm16": base64.b64encode(np.zeros(4000, "<i2").tobytes()).decode()}
                await c.post(f"/v1/streams/{sid}/audio", json=body)
            for _ in range(600):
                st = (await c.get(f"/v1/streams/{sid}/plans")).json()["status"]
                if st["pending"] == 0 and st["utterances"] <= st["plans"] + st["empty"] + st["failed"] + st["skippedBacklog"]:
                    break
                await asyncio.sleep(0.5)
            res = (await c.get(f"/v1/streams/{sid}/plans")).json()
            await c.delete(f"/v1/streams/{sid}")
    plans, status = res["plans"], res["status"]
    ok = [p for p in plans if p["outcome"] in ("ok", "truncated")]
    if args.debug:
        for p in plans:
            d = p.get("delivery", {})
            tm = {k: round(v / 1000, 1) for k, v in p.get("timings", {}).items()}
            print(f"  {p['utteranceId']:4s} {p['videoStartMs'] / 1000:6.1f}s {p['outcome']:8s} {p.get('reason', '')}"
                  f" {d.get('voiceLevel', '')} spk={d.get('speaker', '')} vf={d.get('voicedFraction')} z={d.get('z')}"
                  f" st={d.get('pitchSt')} {p.get('english', '')!r} t={tm}")
    for p in ok[: args.show]:
        d = p["delivery"]
        print(f"[{p['videoStartMs'] / 1000:6.1f}s] {d['voiceLevel']:7s} emph={d['emphasised']} "
              f"{p['english']!r} -> {p['gloss']!r}  ready {p['timings']['speechEndToReadyMs'] / 1000:.1f}s after speech")
    def pct(key, q):
        vals = [p["timings"][key] for p in ok if key in p["timings"]]
        return round(float(np.percentile(vals, q)) / 1000, 2) if vals else None
    if args.save_plans:
        args.save_plans.parent.mkdir(parents=True, exist_ok=True)
        args.save_plans.write_text(json.dumps({"source": str(source), "plans": plans}, indent=1), encoding="utf-8")
    summary = {"clip": Path(source).stem, "audioS": args.seconds, "speed": args.speed, "status": status,
               "stagesP50S": {k: pct(k, 50) for k in ("asrMs", "speakerMs", "analysisMs", "waitMs", "glossWaitMs", "translateMs", "planMs")},
               "speechEndToReadyS": {"p50": pct("speechEndToReadyMs", 50), "p90": pct("speechEndToReadyMs", 90),
                                     "max": pct("speechEndToReadyMs", 100)},
               # What a viewer experiences: the plan exists this long after the speaker started.
               "speechStartToReadyS": _lag_from_start(ok),
               "missingSignShare": round(float(np.mean([len(p["missingSigns"]) / max(1, len(p["plan"]["signs"]))
                                                        for p in ok])), 3) if ok else None,
               "voiceLevels": {lvl: sum(1 for p in ok if p["delivery"]["voiceLevel"] == lvl)
                               for lvl in ("whisper", "soft", "normal", "raised", "shout")}}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _captions(args) -> dict | None:
    if args.captions:
        return json.loads(args.captions.read_text(encoding="utf-8"))
    if args.captions_from:
        plans = json.loads(args.captions_from.read_text(encoding="utf-8"))["plans"]
        cues = [{"startMs": round(p["videoStartMs"]), "endMs": round(p["videoEndMs"]), "text": p["english"]}
                for p in plans if p.get("english")]
        return {"kind": "manual", "lang": "en", "cues": cues}
    return None


def _lag_from_start(ok: list[dict]) -> dict:
    lags = [(p["videoEndMs"] - p["videoStartMs"] + p["timings"]["speechEndToReadyMs"]) / 1000
            for p in ok if "speechEndToReadyMs" in p.get("timings", {})]
    if not lags:
        return {}
    return {"p50": round(float(np.percentile(lags, 50)), 2), "p90": round(float(np.percentile(lags, 90)), 2),
            "max": round(max(lags), 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--show", type=int, default=8)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--debug", action="store_true", help="print every plan with its measurements")
    ap.add_argument("--wav", type=Path, required=True, help="the audio or video file to replay")
    ap.add_argument("--captions", type=Path, help="caption cues to prepare from (the extension's format)")
    ap.add_argument("--captions-from", type=Path, help="make manual caption cues from an earlier --save-plans file")
    ap.add_argument("--wait-prepared", action="store_true", help="with captions: wait until all are glossed first")
    ap.add_argument("--save-plans", type=Path, help="write the full plans (with the slg-motion/1 handoffs) here")
    asyncio.run(main(ap.parse_args()))
