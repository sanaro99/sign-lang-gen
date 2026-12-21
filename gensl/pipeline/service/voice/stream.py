"""Live audio stream pipeline (design sections 2-7, task 2.4).

Audio chunks arrive tagged with video-clock times. The stream keeps a short
buffer, finds Utterances that have closed (500 ms of silence, or a forced
15 s split), and runs each through recognition, delivery analysis,
translation and planning. Results are numbered plans that the Extension
polls. Audio is dropped as soon as its Utterance is handed on, and the
buffer never holds more than 30 s.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .baseline import Baselines
from .delivery import analyze
from .features import HOP, IncrementalFrames
from .plan import PlanParameters, build_plan
from .discourse import Discourse
from .gloss_check import review
from .translate import Translation
from .segment import Span, speech_activity, utterances
from .speakers import SpeakerTracker

SAMPLE_RATE = 16_000
MAX_BUFFER_MS = 30_000
FLOOR_CONTEXT_MS = 5_000
CLOSE_SILENCE_MS = 500
DISCONTINUITY_MS = 400
MAX_CHUNK_SAMPLES = 2 * SAMPLE_RATE
MAX_BACKLOG = 4
CAPTION_TAIL_MS = 300       # audio heard past a caption sentence's end before it is cut


@dataclass
class Dependencies:
    recogniser: Any                                   # voice.asr.Recogniser
    translator: Any                                   # voice.translate.Translator
    duration: Callable[[str], int | None] = lambda g: None
    available: Callable[[str], bool] = lambda g: True
    params: PlanParameters = field(default_factory=PlanParameters)
    # Recognition, speaker embedding and Gemma all run on the CPU here (Ollama
    # reports "100% CPU"). Overlapping them oversubscribes the cores: measured
    # recognition went from 0.6 s to 10 s and translation from 2 s to 10 s.
    # One lock serialises the heavy steps across all streams.
    compute_lock: asyncio.Lock | None = None
    embedder: Any = None                              # voice.speakers.Embedder, optional
    motion: Any = None                                # voice.motion.MotionLibrary, optional
    signir: Any = None                                # voice.signir_client.SignIRClient, optional
    check_retry: bool = True                          # let the gloss check ask the translator once more
    # Best of several glosses (voice/choose.py): config.json gloss.choose. None or mode "off": one gloss.
    choose: dict | None = None
    playable: Callable[[str], bool] | None = None     # can Bruce sign this gloss token (recorded or hand-made)

    async def heavy(self, fn, *args):
        if self.compute_lock is None:
            return await fn(*args)
        async with self.compute_lock:
            return await fn(*args)


class Rehearsal:
    """Plans per video, in memory; optionally persisted (Requirement 10). Never audio."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder
        self._mem: dict[str, dict[int, dict]] = {}

    @staticmethod
    def key_hash(video_key: str) -> str:
        return hashlib.sha256(video_key.encode("utf-8")).hexdigest()[:32]

    def put(self, video_key: str, plan: dict, persist: bool) -> None:
        bucket = self._mem.setdefault(video_key, {})
        bucket[int(round(plan["videoStartMs"] / 100.0)) * 100] = plan
        if persist and self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / f"{self.key_hash(video_key)}.json"
            path.write_text(json.dumps(list(bucket.values())), encoding="utf-8")

    def get(self, video_key: str, from_ms: float, to_ms: float) -> list[dict]:
        bucket = self._mem.get(video_key)
        if bucket is None and self.folder is not None:
            path = self.folder / f"{self.key_hash(video_key)}.json"
            if path.is_file():
                bucket = {int(round(p["videoStartMs"] / 100.0)) * 100: p
                          for p in json.loads(path.read_text(encoding="utf-8"))}
                self._mem[video_key] = bucket
        if not bucket:
            return []
        return sorted((p for k, p in bucket.items() if from_ms <= k <= to_ms), key=lambda p: p["videoStartMs"])


class AudioStream:
    def __init__(self, stream_id: str, video_key: str, deps: Dependencies, rehearsal: Rehearsal | None = None,
                 persist: bool = False, guide=None) -> None:
        self.id, self.video_key, self.deps = stream_id, video_key, deps
        # A caption preparation job for this video (voice/prepare.py CaptionPrepareJob), or None. With one, the
        # stream cuts the audio at the captions' sentences, takes their words from the captions instead of speech
        # recognition, and signs each with the gloss the job made ahead of time: only the voice is analysed live.
        self.guide = guide
        self._guided: set[int] = set()       # caption sentences already handed on in this epoch
        self.rehearsal, self.persist = rehearsal, persist
        self.epoch = 0
        self.closed = False
        self.touched = time.monotonic()
        self.baselines = Baselines()
        self.speakers = SpeakerTracker()
        self.ctx = SignContext(f"live:{stream_id}")   # translator memory, referents and loci, face mood
        self.plans: list[dict] = []
        self.counters = {"chunks": 0, "utterances": 0, "plans": 0, "empty": 0, "failed": 0,
                         "skippedBacklog": 0, "resets": 0}
        self._utt_n = 0
        self._reset_buffers()
        self._queue: asyncio.Queue = asyncio.Queue()          # closed Utterances awaiting recognition
        self._translate_q: asyncio.Queue = asyncio.Queue()    # analysed Utterances awaiting translation
        self._scan_lock = asyncio.Lock()
        # Two stages so recognising the next Utterance overlaps translating this one.
        self._workers = [asyncio.create_task(self._work()), asyncio.create_task(self._translate_work())]

    # ------------------------------------------------------------ buffers
    def _reset_buffers(self) -> None:
        self.buf = np.zeros(0, dtype=np.int16)
        self.buf_start_ms = 0.0          # audio clock of buf[0]
        self.audio_end_ms = 0.0          # audio clock of the end of the newest chunk
        self.processed_until = 0.0
        self.features = IncrementalFrames(0)
        self.anchors: list[tuple[float, float, float]] = []   # (audio_ms, video_ms, wall)
        self.last_video_end: float | None = None

    def reset(self, video_ms: float | None = None) -> None:
        self.epoch += 1
        self.counters["resets"] += 1
        for q in (self._queue, getattr(self, "_translate_q", None)):
            while q is not None and not q.empty():
                q.get_nowait()
        self._reset_buffers()
        self._guided = set()

    def audio_ms(self, video_ms: float) -> float:
        """The audio clock at a video time (the inverse of video_ms, within the current epoch)."""
        if not self.anchors:
            return video_ms
        a = np.array([x[0] for x in self.anchors])
        v = np.array([x[1] for x in self.anchors])
        order = np.argsort(v, kind="stable")
        return float(np.interp(video_ms, v[order], a[order]))

    def video_ms(self, audio_ms: float) -> float:
        if not self.anchors:
            return audio_ms
        a = np.array([x[0] for x in self.anchors])
        v = np.array([x[1] for x in self.anchors])
        return float(np.interp(audio_ms, a, v))

    def _wall(self, audio_ms: float) -> float:
        if not self.anchors:
            return time.monotonic()
        a = np.array([x[0] for x in self.anchors])
        w = np.array([x[2] for x in self.anchors])
        return float(np.interp(audio_ms, a, w))

    # ------------------------------------------------------------- input
    async def push(self, seq: int, video_start_ms: float, video_end_ms: float, pcm: np.ndarray) -> None:
        if self.closed:
            return
        self.touched = time.monotonic()
        self.counters["chunks"] += 1
        if self.last_video_end is not None and abs(video_start_ms - self.last_video_end) > DISCONTINUITY_MS:
            self.reset(video_start_ms)      # an unannounced seek
        now = time.monotonic()
        start_audio = self.audio_end_ms
        self.buf = np.concatenate([self.buf, pcm.astype(np.int16)])
        self.audio_end_ms += len(pcm) * 1000.0 / SAMPLE_RATE
        if not self.anchors or self.anchors[-1][0] != start_audio:
            self.anchors.append((start_audio, video_start_ms, now))
        self.anchors.append((self.audio_end_ms, video_end_ms, now))
        self.anchors = [x for x in self.anchors if x[0] >= self.audio_end_ms - MAX_BUFFER_MS - 1000] or self.anchors[-2:]
        self.last_video_end = video_end_ms
        if self._scan_lock.locked():
            return                          # the running scan will see this audio next time
        async with self._scan_lock:
            await asyncio.to_thread(self._scan, self.epoch)

    def _scan(self, epoch: int) -> None:
        """Find closed Utterances in the buffer and queue them (runs in a worker thread)."""
        if epoch != self.epoch or self.buf.size < SAMPLE_RATE // 2:
            return
        buf, start = self.buf, self.buf_start_ms
        frames = self.features.update(buf)
        if len(frames) < 50:
            return
        act = speech_activity(frames)
        end = float(frames.t_ms[-1]) + 10          # last final frame, not the raw buffer end
        if self.guide is not None and self.guide.phase != "failed":   # a failed job: recognise speech as usual
            self._scan_captions(epoch, buf, start, end, frames, act)
            self._trim(epoch, start, end)
            return
        spans = utterances(frames, act)
        new = [s for s in spans if s.start_ms >= self.processed_until - 10]
        for i, s in enumerate(new):
            forced = i + 1 < len(new) and new[i + 1].start_ms - s.end_ms < CLOSE_SILENCE_MS
            if end - s.end_ms < CLOSE_SILENCE_MS and not forced:
                break
            a0 = int((s.start_ms - start) * SAMPLE_RATE / 1000)
            a1 = int((s.end_ms - start) * SAMPLE_RATE / 1000)
            self._utt_n += 1
            self._queue.put_nowait({"epoch": epoch, "id": f"u{self._utt_n}", "span": s, "audio": buf[a0:a1].copy(),
                                    "frames": frames, "act": act, "closedAt": time.monotonic(),
                                    "speechEndWall": self._wall(s.end_ms)})
            self.counters["utterances"] += 1
            self.processed_until = s.end_ms
        self._trim(epoch, start, end)

    def _scan_captions(self, epoch: int, buf, start: float, end: float, frames, act) -> None:
        """Queue each caption sentence whose audio has fully arrived, cut at the caption's times."""
        from .delivery import Word
        v_from, v_to = self.video_ms(start), self.video_ms(end)
        groups = self.guide.groups
        for s in self.guide.sentences:
            if s.index in self._guided:
                continue
            if s.start_ms < v_from - 50:          # began before this audio did (a seek into it): not signed
                if s.end_ms <= v_to:
                    self._guided.add(s.index)
                continue
            if s.end_ms + CAPTION_TAIL_MS > v_to:
                break                             # sentences are in time order: the rest are not heard yet
            a0, a1 = self.audio_ms(s.start_ms), self.audio_ms(s.end_ms)
            words = [Word(w.text, int(self.audio_ms(w.start_ms)), int(self.audio_ms(w.end_ms)))
                     for w in groups[s.index]]
            i0, i1 = int((a0 - start) * SAMPLE_RATE / 1000), int((a1 - start) * SAMPLE_RATE / 1000)
            self._guided.add(s.index)
            self._queue.put_nowait({"epoch": epoch, "id": f"c{s.index + 1}", "span": Span(int(a0), int(a1)),
                                    "audio": buf[max(0, i0):max(0, i1)].copy(), "frames": frames, "act": act,
                                    "closedAt": time.monotonic(), "speechEndWall": self._wall(a1),
                                    "words": words, "captionIndex": s.index})
            self.counters["utterances"] += 1
            self.processed_until = max(self.processed_until, a1)

    def _trim(self, epoch: int, start: float, end: float) -> None:
        # Drop audio already handed on, keeping 5 s for the noise floor; never exceed 30 s.
        keep_from = max(self.processed_until - FLOOR_CONTEXT_MS, end - MAX_BUFFER_MS, start)
        cut_frames = int((keep_from - start) // 10)
        if cut_frames > 0 and epoch == self.epoch:
            self.buf = self.buf[cut_frames * HOP:]
            self.buf_start_ms = start + cut_frames * 10
            self.features.drop_front(cut_frames)

    # ------------------------------------------------------------ worker
    async def _work(self) -> None:
        while True:
            job = await self._queue.get()
            if job["epoch"] != self.epoch or self.closed:
                continue
            if self._queue.qsize() + self._translate_q.qsize() >= MAX_BACKLOG:
                self.counters["skippedBacklog"] += 1
                self._emit(job, {"outcome": "skipped", "reason": "backlog"})
                continue
            try:
                await self._listen(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:          # never log audio or text
                self.counters["failed"] += 1
                self._emit(job, {"outcome": "failed", "reason": type(exc).__name__})

    async def _translate_work(self) -> None:
        while True:
            job = await self._translate_q.get()
            if job["epoch"] != self.epoch or self.closed:
                continue
            try:
                await self._sign(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.counters["failed"] += 1
                self._emit(job, {"outcome": "failed", "reason": type(exc).__name__})

    async def _listen(self, job: dict) -> None:
        """Stage 1: recognition, speaker and delivery analysis."""
        span: Span = job["span"]
        timings: dict[str, float] = job.setdefault("timings", {})
        audio = job.pop("audio")
        if job.get("words") is not None:       # a caption sentence: its words come from the captions
            words = job.pop("words")
        else:
            t = time.perf_counter()
            words = await self.deps.heavy(asyncio.to_thread, self.deps.recogniser.transcribe, audio, int(span.start_ms))
            timings["asrMs"] = (time.perf_counter() - t) * 1000
            words = [w for w in words if span.start_ms - 100 <= w.start_ms <= span.end_ms + 100]
        if not words or job["epoch"] != self.epoch:
            self.counters["empty"] += 1
            return
        embedding = None
        speech_s = (span.end_ms - span.start_ms) / 1000.0
        if self.deps.embedder is not None and speech_s >= 1.0:
            t = time.perf_counter()
            embedding = await self.deps.heavy(asyncio.to_thread, self.deps.embedder.embed, audio)
            timings["speakerMs"] = (time.perf_counter() - t) * 1000
        del audio                              # audio is discarded once recognised and embedded
        who = self.speakers.assign(embedding, speech_s)
        t = time.perf_counter()
        d = await asyncio.to_thread(analyze, job["frames"], job["act"], words, span,
                                    self.baselines.get(who.speaker), job["id"], who.speaker, who.confidence)
        timings["analysisMs"] = (time.perf_counter() - t) * 1000
        job["frames"] = job["act"] = None
        job.update(delivery=d, who=who, listenedAt=time.monotonic())
        self._translate_q.put_nowait(job)

    async def _sign(self, job: dict) -> None:
        """Stage 2: translation, planning and timing."""
        span: Span = job["span"]
        d, who, timings = job["delivery"], job["who"], job["timings"]
        timings["waitMs"] = (time.monotonic() - job["listenedAt"]) * 1000
        alive = lambda: job["epoch"] == self.epoch and not self.closed
        slot = who.slot if len(self.speakers.centroids) > 1 else None
        if job.get("captionIndex") is not None and self.guide is not None:
            # The gloss was made ahead of time from the captions; only the voice-shaped plan is made now.
            t = time.perf_counter()
            g = await self.guide.gloss_for(job["captionIndex"], self.ctx, d, alive, timings)
            timings["glossWaitMs"] = (time.perf_counter() - t) * 1000
            body = g if g is None or isinstance(g, dict) else \
                await plan_utterance(self.deps, self.ctx, d, g, job["id"], who.speaker, who.confidence, slot, timings)
            if body is not None and not alive():
                body = None
        else:
            body = await sign_utterance(self.deps, self.ctx, d, job["id"], who.speaker, who.confidence, slot, alive,
                                        timings)
        if body is None:
            if alive():
                self.counters["empty"] += 1
            return
        if body["outcome"] not in ("ok", "truncated"):
            self.counters["failed"] += 1
            self._emit(job, body)
            return
        v0, v1 = self.video_ms(span.start_ms), self.video_ms(span.end_ms)
        audio_len = max(span.end_ms - span.start_ms, 1.0)
        timings["speechEndToReadyMs"] = (time.monotonic() - job["speechEndWall"]) * 1000
        body["timings"] = {k: round(v, 1) for k, v in timings.items()}
        self._emit(job, {"videoStartMs": round(v0, 1), "videoEndMs": round(v1, 1),
                         "timeScale": round((v1 - v0) / audio_len, 4), **body})

    def _emit(self, job: dict, body: dict) -> None:
        span: Span = job["span"]
        body.setdefault("videoStartMs", round(self.video_ms(span.start_ms), 1))
        body.setdefault("videoEndMs", round(self.video_ms(span.end_ms), 1))
        out = {"seq": len(self.plans) + 1, "utteranceId": job["id"], **body}
        self.plans.append(out)
        if body.get("outcome") in ("ok", "truncated"):
            self.counters["plans"] += 1
            if self.rehearsal is not None:
                self.rehearsal.put(self.video_key, out, self.persist)
        if len(self.plans) > 200:              # keep memory bounded; the Extension polls promptly
            self.plans = self.plans[-200:]

    def plans_after(self, n: int) -> list[dict]:
        self.touched = time.monotonic()
        return [p for p in self.plans if p["seq"] > n]

    def status(self) -> dict:
        return {"epoch": self.epoch, "pending": self._queue.qsize() + self._translate_q.qsize(),
                "bufferedMs": round(self.audio_end_ms - self.buf_start_ms),
                **self.counters}

    async def close(self) -> None:
        self.closed = True
        self.reset()
        for w in self._workers:
            w.cancel()
        for w in self._workers:
            try:
                await w
            except (asyncio.CancelledError, Exception):
                pass
        self.buf = np.zeros(0, dtype=np.int16)
        if hasattr(self.deps.translator, "forget"):
            self.deps.translator.forget(f"live:{self.id}")



@dataclass
class SignContext:
    """What carries from one sentence to the next in one conversation: the translator's memory key,
    referents and their places in signing space, and the face's mood."""
    conv: str
    discourse: Discourse = field(default_factory=Discourse)
    affect_state: dict = field(default_factory=dict)


@dataclass
class Glossed:
    """A sentence's checked gloss: the slow part of signing it (translation, best-of-several, gloss check)."""
    tr: Translation
    checked: Any            # voice.gloss_check.Review
    choice: Any = None      # voice.choose.Choice, when best-of-several ran


async def sign_utterance(deps: Dependencies, ctx: SignContext, d, utt_id: str, speaker: str, confidence: float,
                         slot, alive: Callable[[], bool], timings: dict) -> dict | None:
    """Translation, gloss check, signing plan and motion for one sentence's Delivery.

    Shared by live audio (AudioStream) and whole-video preparation (voice/prepare.py).
    Returns the plan body without video times, a failure body (outcome other than ok/truncated), or None
    when nothing should be signed (only fillers, or `alive()` turned false while working)."""
    g = await gloss_utterance(deps, ctx, d, alive, timings)
    if g is None or isinstance(g, dict):
        return g
    return await plan_utterance(deps, ctx, d, g, utt_id, speaker, confidence, slot, timings)


async def gloss_utterance(deps: Dependencies, ctx: SignContext, d, alive: Callable[[], bool],
                          timings: dict) -> Glossed | dict | None:
    """The gloss for one sentence, checked: a Glossed, a failure body, or None (nothing to sign, or stale).
    Caption preparation (voice/prepare.py) runs this ahead of time; live audio then only plans."""
    t = time.perf_counter()
    tr = await deps.heavy(deps.translator.translate, ctx.conv, d)
    timings["translateMs"] = (time.perf_counter() - t) * 1000
    if not alive() or not tr.english.strip():       # stale, or only fillers were heard
        return None
    if tr.outcome != "ok" and not tr.gloss:
        return {"outcome": tr.outcome, "english": tr.english, "delivery": _summary(d)}
    # Best of several glosses when the first one shows a problem (voice/choose.py). It replaces the gloss
    # check's one retry: its "fix" candidate is that retry, judged together with the other candidates.
    choice = None
    cc = deps.choose or {}
    if cc.get("mode", "off") != "off" and tr.gloss:
        t = time.perf_counter()
        choice = await choose_gloss(deps, ctx.conv, d, tr, cc)
        timings["chooseMs"] = (time.perf_counter() - t) * 1000
        if not alive():
            return None
        if choice.picked.source != "first":
            extras = {**(choice.picked.extras or {}), "picked": choice.picked.source}
            tr = Translation(tr.english, choice.gloss, choice.picked.outcome, tr.usage, extras)
    # Check the gloss before the avatar signs it: sanity, SignIR, at most one retry (voice/gloss_check.py).
    t = time.perf_counter()

    async def retranslate(note: str):
        again = await deps.heavy(deps.translator.translate, ctx.conv, d, note)
        return again.gloss, again.outcome

    retry = deps.check_retry and choice is None
    checked = await review(tr.english, tr.gloss, tr.outcome, deps.signir, retranslate if retry else None)
    timings["checkMs"] = (time.perf_counter() - t) * 1000
    if not alive():
        return None
    if checked.gloss != tr.gloss:
        tr = Translation(tr.english, checked.gloss, "ok", tr.usage, tr.extras)
    if hasattr(deps.translator, "remember"):
        deps.translator.remember(ctx.conv, tr.english, tr.gloss)
    if deps.motion is not None and deps.motion.available:
        from .motion import names_in, tidy_gloss
        tidy = tidy_gloss(tr.gloss, deps.motion, names_in(tr.gloss, [w.text for w in d.words]))
        if tidy != tr.gloss:   # NOVEMBER2000 -> NOVEMBER 2000, FOR-FUN -> FOR FUN: signed, not spelled
            tr = Translation(tr.english, tidy, tr.outcome, tr.usage, {**(tr.extras or {}), "tidied": True})
    return Glossed(tr, checked, choice)


async def plan_utterance(deps: Dependencies, ctx: SignContext, d, g: Glossed, utt_id: str, speaker: str,
                         confidence: float, slot, timings: dict) -> dict:
    """Signing plan and motion for one sentence's Delivery and its checked gloss. Quick: no model calls."""
    tr, checked, choice = g.tr, g.checked, g.choice
    t = time.perf_counter()
    duration = deps.duration
    if deps.motion is not None and deps.motion.available:
        duration = deps.motion.lookup_for(tr.gloss, [w.text for w in d.words])   # names are spelled
    plan = await asyncio.to_thread(build_plan, d, tr.gloss, duration, deps.params, None, ctx.affect_state, slot)
    timings["planMs"] = (time.perf_counter() - t) * 1000
    ctx.affect_state = plan.affect_state
    motion = None
    if deps.motion is not None and deps.motion.available:
        t = time.perf_counter()
        facts = await asyncio.to_thread(deps.signir.facts, tr.english.replace("*", "")) \
            if deps.signir is not None else {"status": "unavailable", "reason": "SignIR client not configured"}
        timings["signirMs"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        resolution = ctx.discourse.resolve(utt_id, [w.text for w in d.words], speaker, confidence, facts)
        from .motion import build_motion
        motion = await asyncio.to_thread(build_motion, plan, tr.gloss, d, facts, resolution, deps.motion,
                                         tr.english.replace("*", ""))
        timings["motionMs"] = (time.perf_counter() - t) * 1000
    missing = sorted({s.gloss for s in plan.signs if not deps.available(s.gloss)})
    if motion is not None:
        missing = sorted({u["gloss"] for u in motion["unsupported"] if u["kind"] == "missing"})
    return {"outcome": tr.outcome, "english": tr.english, "gloss": tr.gloss,
            "plan": plan.to_dict(), "delivery": _summary(d), "missingSigns": missing,
            "check": checked.to_dict(),
            **({"choice": choice.to_dict()} if choice else {}),
            **({"translation": tr.extras} if tr.extras else {}),
            **({"motion": motion} if motion else {})}


async def choose_gloss(deps: Dependencies, doc_id: str, d, tr: Translation, cc: dict):
    """Make up to `cc["candidates"]` glosses for this utterance and pick the best (voice/choose.py)."""
    from .choose import Candidate, choose, drop_negation, plan_sources, strip_marks
    from .gloss_check import _alarms, describe
    from .plain import is_hard
    translator, heavy = deps.translator, deps.heavy
    english = strip_marks(tr.english)
    hard = is_hard(english, int(cc.get("plainMinWords", 14)))
    can_plain = bool(cc.get("plainRewrite", True)) and getattr(translator, "can_rewrite", False)
    sources = plan_sources(int(cc.get("candidates", 3)), list(cc.get("order", ["plain", "fix", "sample"])),
                           hard if can_plain else [])
    first = Candidate(tr.gloss, tr.outcome, "first", tr.english, (tr.usage or {}).get("latencyS", 0.0),
                      extras=tr.extras, usage=tr.usage)
    temperature = float(cc.get("temperature", 0.7))
    notes: dict = {}

    async def make(source: str):
        if source == "drop-not":
            return drop_negation(english, first)
        if source == "plain":
            rw = await heavy(lambda: translator.rewrite(tr.english))
            rw.why = hard
            notes["rewrite"] = rw.to_dict()
            if not rw.kept:
                return None
            again = await heavy(lambda: translator.translate(doc_id, d, english=rw.text))
        elif source == "fix":
            ok = (first.signir or {}).get("status") == "ok"
            high = _alarms(first.signir["checks"], "high") if ok else {}
            if not (high or first.sanity):
                return None
            again = await heavy(lambda: translator.translate(doc_id, d, describe(first.sanity, high)))
        else:
            seed = int(source.rsplit("-", 1)[1])
            again = await heavy(lambda: translator.translate(doc_id, d, temperature=temperature, seed=seed))
        return Candidate(again.gloss, again.outcome, source, again.english,
                         (again.usage or {}).get("latencyS", 0.0), extras=again.extras, usage=again.usage)

    choice = await choose(english, first, make, sources, deps.signir, deps.playable,
                          cc.get("mode", "problems"), int(cc.get("unplayableTrigger", 2)))
    choice.rewrite = notes.get("rewrite")
    return choice


def _summary(d) -> dict:
    """What the 'Why this signing?' panel shows (Requirement 11.3)."""
    m = d.measures
    return {"voiceLevel": d.voice_level, "effort": round(d.effort, 2), "rateRatio": round(d.rate_ratio, 2),
            "arousal": round(d.arousal, 2), "valence": round(d.valence, 2), "contour": d.contour,
            "emphasised": [w.text for w in d.words if w.prominent], "speaker": d.speaker,
            "hesitations": len(d.hesitations), "pauses": len([p for p in d.pauses if p.cls != "brief"]),
            "voicedFraction": round(d.voiced_fraction, 2),
            "z": {k: round(m.get(k, 0.0), 2) for k in ("loud_z", "pitch_z", "tilt_z", "rate_z")},
            "pitchSt": round(m.get("pitch_st", 0.0), 1)}


def decode_chunk(body: dict) -> tuple[int, float, float, np.ndarray]:
    """Validate one audio chunk (contract v1). Raises ValueError."""
    if set(body) != {"seq", "videoStartMs", "videoEndMs", "sampleRate", "pcm16"}:
        raise ValueError("fields")
    seq, v0, v1, sr, data = body["seq"], body["videoStartMs"], body["videoEndMs"], body["sampleRate"], body["pcm16"]
    if type(seq) is not int or seq < 0 or sr != SAMPLE_RATE or not isinstance(data, str):
        raise ValueError("types")
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in (v0, v1)) or v1 < v0:
        raise ValueError("times")
    raw = base64.b64decode(data, validate=True)
    if len(raw) % 2 or len(raw) // 2 > MAX_CHUNK_SAMPLES:
        raise ValueError("size")
    if v1 - v0 > 8000:
        raise ValueError("span")
    return seq, float(v0), float(v1), np.frombuffer(raw, dtype="<i2")
