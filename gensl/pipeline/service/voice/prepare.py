"""Whole-video preparation: download the video's audio once, then sign it all in the background.

Live audio can only be translated after each sentence is heard, so on a laptop the signing runs about
6 seconds behind the speaker. Instead, when the viewer turns signing on, this service downloads the
video's whole audio (yt-dlp), finds every sentence in it, and translates them one after another in the
background, starting at the viewer's position, even while the video is paused. Each finished sentence
is saved in the rehearsal store for the video, so the extension plays it at its speech time. Playback is
never blocked: sentences not ready yet are simply not signed.

The audio goes through exactly the same steps as live audio (speech recognition, speaker and voice
analysis, translation, gloss check, signing plan and motion), so voice tone still shapes the signing.
The downloaded file is deleted as soon as it is decoded; the decoded audio stays in memory only until
every sentence has been recognised.

DEMO ONLY: downloading YouTube audio is a stand-in for the prototype. Before real users, get
YouTube's permission or replace this (see pipeline/README.md, "Whole-video preparation").
"""
from __future__ import annotations

import asyncio
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .baseline import Baselines
from .delivery import analyze
from .features import compute_frames
from .segment import Span, speech_activity, utterances
from .speakers import SpeakerTracker
from .stream import SAMPLE_RATE, Dependencies, Glossed, Rehearsal, SignContext, gloss_utterance, sign_utterance

VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
MAX_VIDEO_S = 3 * 3600          # longer videos are not downloaded
AHEAD_LISTEN = 3                # recognise this many sentences ahead of the one being translated


class PrepareError(Exception):
    """A failure the extension can explain: `category` is one of CATEGORIES."""
    CATEGORIES = ("downloader_missing", "download_failed", "live_video", "too_long", "no_speech")

    def __init__(self, category: str, message: str = "") -> None:
        super().__init__(message or category)
        self.category = category


def decode(path: Path) -> np.ndarray:
    """Any audio or video file, as 16 kHz mono int16."""
    import av
    out = []
    with av.open(str(path)) as c:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        for frame in c.decode(c.streams.audio[0]):
            for f in resampler.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    if not out:
        raise PrepareError("no_speech", "no audio in the file")
    return np.concatenate(out).astype(np.int16)


def download_audio(video_id: str) -> np.ndarray:
    """The video's audio track from YouTube, decoded; the downloaded file is deleted before returning."""
    if not VIDEO_ID.fullmatch(video_id):
        raise PrepareError("download_failed", "not a YouTube video id")
    try:
        import yt_dlp
    except ImportError:
        raise PrepareError("downloader_missing", "pip install yt-dlp") from None
    with tempfile.TemporaryDirectory(prefix="gensl-audio-") as tmp:
        opts = {"format": "bestaudio/best", "outtmpl": str(Path(tmp) / "audio.%(ext)s"), "quiet": True,
                "no_warnings": True, "noprogress": True, "noplaylist": True, "cachedir": False}
        try:
            with yt_dlp.YoutubeDL(opts) as y:
                info = y.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
                if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
                    raise PrepareError("live_video")
                if (info.get("duration") or 0) > MAX_VIDEO_S:
                    raise PrepareError("too_long")
                y.process_ie_result(info, download=True)
        except PrepareError:
            raise
        except Exception as exc:
            raise PrepareError("download_failed", type(exc).__name__) from None
        files = [p for p in Path(tmp).iterdir() if p.is_file() and not p.name.endswith(".part")]
        if not files:
            raise PrepareError("download_failed", "nothing downloaded")
        return decode(files[0])


def downloader_available() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class Sentence:
    index: int
    span: Span
    status: str = "waiting"        # waiting, heard, working, done, empty, failed
    job: dict | None = None        # recognition and voice analysis, once heard

    @property
    def start_ms(self) -> int:
        return self.span.start_ms

    @property
    def end_ms(self) -> int:
        return self.span.end_ms


class PrepareJob:
    """One video: download, find sentences, then recognise and sign them nearest the viewer first."""

    def __init__(self, job_id: str, video_key: str, video_id: str, deps: Dependencies, rehearsal: Rehearsal,
                 persist: bool, from_ms: float = 0.0, fetch: Callable[[str], np.ndarray] = download_audio) -> None:
        self.id, self.video_key, self.video_id = job_id, video_key, video_id
        self.deps, self.rehearsal, self.persist, self.fetch = deps, rehearsal, persist, fetch
        self.position = max(0.0, float(from_ms))
        self.phase = "downloading"     # downloading, finding_speech, signing, complete, failed
        self.error: str | None = None
        self.closed = False
        self.touched = time.monotonic()
        self.started = time.monotonic()
        self.audio_ms: float | None = None
        self.sentences: list[Sentence] = []
        self.ctx = SignContext(f"prepare:{job_id}")
        self.baselines = Baselines()
        self.speakers = SpeakerTracker()
        self.plans: list[dict] = []
        self.counters = {"done": 0, "empty": 0, "failed": 0}
        self.timings: dict[str, float] = {}
        self._pcm: np.ndarray | None = None
        self._frames = self._act = None
        self._task = asyncio.create_task(self._run())

    # ------------------------------------------------------------ order
    def seek(self, video_ms: float) -> None:
        """The viewer is here now: sentences from here on are worked on first."""
        self.touched = time.monotonic()
        self.position = max(0.0, float(video_ms))

    def _order(self) -> list[Sentence]:
        """Sentences still to do: those ending after the viewer's position in time order, then earlier ones."""
        todo = [s for s in self.sentences if s.status in ("waiting", "heard")]
        ahead = [s for s in todo if s.end_ms > self.position]
        return ahead + [s for s in todo if s.end_ms <= self.position]

    # ------------------------------------------------------------ work
    async def _run(self) -> None:
        try:
            t = time.perf_counter()
            pcm = await asyncio.to_thread(self.fetch, self.video_id)
            self.timings["downloadMs"] = (time.perf_counter() - t) * 1000
            if self.closed:
                return
            self.phase = "finding_speech"
            self.audio_ms = len(pcm) * 1000.0 / SAMPLE_RATE
            t = time.perf_counter()
            frames = await asyncio.to_thread(compute_frames, pcm)
            act = await asyncio.to_thread(speech_activity, frames)
            spans = await asyncio.to_thread(utterances, frames, act)
            self.timings["findSpeechMs"] = (time.perf_counter() - t) * 1000
            if not spans:
                raise PrepareError("no_speech")
            self._pcm, self._frames, self._act = pcm, frames, act
            self.sentences = [Sentence(i, s) for i, s in enumerate(spans)]
            self._skip_already_prepared()
            self.phase = "signing"
            while not self.closed:
                order = self._order()
                if not order:
                    break
                for s in order[:AHEAD_LISTEN + 1]:      # recognition is quick; keep a few ready
                    if s.status == "waiting":
                        await self._listen(s)
                        if self.closed:
                            return
                s = next((x for x in self._order() if x.status == "heard"), None)
                if s is not None:
                    await self._sign(s)
            if not self.closed:
                self.phase = "complete"
        except asyncio.CancelledError:
            raise
        except PrepareError as exc:
            self.phase, self.error = "failed", exc.category
        except Exception as exc:                           # never log audio or text
            self.phase, self.error = "failed", "download_failed" if self.audio_ms is None else type(exc).__name__
        finally:
            self._pcm = self._frames = self._act = None   # audio dropped once every sentence is done

    def _skip_already_prepared(self) -> None:
        """Sentences saved from an earlier visit to this video are not done again."""
        have = {round(p["videoStartMs"] / 100.0) * 100
                for p in self.rehearsal.get(self.video_key, 0, 48 * 3600_000)
                if (p.get("delivery") or {}).get("source") == "prepared"}
        for s in self.sentences:
            if round(s.start_ms / 100.0) * 100 in have:
                s.status = "done"
                self.counters["done"] += 1

    async def _listen(self, s: Sentence) -> None:
        """Speech recognition, speaker and voice analysis for one sentence (as AudioStream._listen)."""
        span = s.span
        a0, a1 = int(span.start_ms * SAMPLE_RATE / 1000), int(span.end_ms * SAMPLE_RATE / 1000)
        audio = self._pcm[a0:a1].copy()
        timings: dict[str, float] = {}
        utt_id = f"p{s.index + 1}"
        try:
            t = time.perf_counter()
            words = await self.deps.heavy(asyncio.to_thread, self.deps.recogniser.transcribe, audio, int(span.start_ms))
            timings["asrMs"] = (time.perf_counter() - t) * 1000
            words = [w for w in words if span.start_ms - 100 <= w.start_ms <= span.end_ms + 100]
            if not words:
                s.status = "empty"
                self.counters["empty"] += 1
                return
            embedding = None
            speech_s = (span.end_ms - span.start_ms) / 1000.0
            if self.deps.embedder is not None and speech_s >= 1.0:
                embedding = await self.deps.heavy(asyncio.to_thread, self.deps.embedder.embed, audio)
            who = self.speakers.assign(embedding, speech_s)
            d = await asyncio.to_thread(analyze, self._frames, self._act, words, span,
                                        self.baselines.get(who.speaker), utt_id, who.speaker, who.confidence)
            s.job = {"id": utt_id, "delivery": d, "who": who, "timings": timings}
            s.status = "heard"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            s.status = "failed"
            self.counters["failed"] += 1
            self._add(s, utt_id, {"outcome": "failed", "reason": type(exc).__name__})

    async def _sign(self, s: Sentence) -> None:
        job = s.job or {}
        s.status = "working"
        d, who, timings = job["delivery"], job["who"], job["timings"]
        slot = who.slot if len(self.speakers.centroids) > 1 else None
        try:
            body = await sign_utterance(self.deps, self.ctx, d, job["id"], who.speaker, who.confidence, slot,
                                        lambda: not self.closed, timings)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            s.status = "failed"
            self.counters["failed"] += 1
            self._add(s, job["id"], {"outcome": "failed", "reason": type(exc).__name__})
            return
        s.job = None
        if self.closed:
            return
        if body is None:
            s.status = "empty"
            self.counters["empty"] += 1
            return
        if body["outcome"] not in ("ok", "truncated"):
            s.status = "failed"
            self.counters["failed"] += 1
            self._add(s, job["id"], body)
            return
        body["delivery"]["source"] = "prepared"
        body["timings"] = {k: round(v, 1) for k, v in timings.items()}
        s.status = "done"
        self.counters["done"] += 1
        self._add(s, job["id"], {"videoStartMs": float(s.start_ms), "videoEndMs": float(s.end_ms),
                                 "timeScale": 1.0, **body})

    def _add(self, s: Sentence, utt_id: str, body: dict) -> None:
        body.setdefault("videoStartMs", float(s.start_ms))
        body.setdefault("videoEndMs", float(s.end_ms))
        out = {"seq": len(self.plans) + 1, "utteranceId": utt_id, **body}
        self.plans.append(out)
        if body.get("outcome") in ("ok", "truncated"):
            self.rehearsal.put(self.video_key, out, self.persist)

    # ------------------------------------------------------------ reading
    def plans_after(self, n: int) -> list[dict]:
        self.touched = time.monotonic()
        return [p for p in self.plans if p["seq"] > n]

    def ready_until_ms(self) -> float | None:
        """Video time up to which every sentence from the viewer's position on is ready (or has nothing
        to sign). None means to the end of the video."""
        if not self.sentences:
            return self.position
        for s in self.sentences:
            if s.end_ms <= self.position:
                continue
            if s.status in ("waiting", "heard", "working"):
                return max(self.position, float(s.start_ms))
        return None

    def status(self) -> dict:
        total = len(self.sentences)
        finished = sum(1 for s in self.sentences if s.status in ("done", "empty", "failed"))
        ready = self.ready_until_ms()
        return {"phase": self.phase, "error": self.error, "total": total, "finished": finished,
                "readyUntilMs": None if ready is None else round(ready, 1),
                "durationMs": None if self.audio_ms is None else round(self.audio_ms),
                "position": round(self.position, 1), "elapsedMs": round((time.monotonic() - self.started) * 1000),
                **self.counters, "timings": {k: round(v) for k, v in self.timings.items()}}

    async def close(self) -> None:
        self.closed = True
        self._task.cancel()
        try:
            await self._task
        except (asyncio.CancelledError, Exception):
            pass
        self._pcm = self._frames = self._act = None
        if hasattr(self.deps.translator, "forget"):
            self.deps.translator.forget(self.ctx.conv)


class CaptionPrepareJob(PrepareJob):
    """One video, from the captions the viewer's browser sent: every sentence's gloss ahead of time.

    No audio is downloaded and no speech is recognised. The job translates and checks each caption sentence
    (the slow part, about 1.5 s a sentence on the hosted server), nearest the viewer first, even while the video
    is paused. The live audio stream then signs each sentence as it is heard, with the voice's delivery, using
    the gloss made here (`glossed`), so live signing only analyses the voice and plans (voice/stream.py).
    Plans are made by the live stream, not here; this job reports progress only."""

    def __init__(self, job_id: str, video_key: str, captions, deps: Dependencies, rehearsal: Rehearsal,
                 persist: bool, from_ms: float = 0.0) -> None:
        from .captions import sentences
        self.captions = captions
        self.groups = sentences(captions.words)
        self.glossed: dict[int, Glossed | dict | None] = {}
        self._waiters: dict[int, asyncio.Event] = {}
        super().__init__(job_id, video_key, "", deps, rehearsal, persist, from_ms, fetch=lambda _id: None)
        self.video_id = ""

    def sentence_at(self, start_ms: float, end_ms: float) -> list[int]:
        """Indexes of caption sentences that lie within [start_ms, end_ms] of video time."""
        return [s.index for s in self.sentences if s.start_ms >= start_ms and s.end_ms <= end_ms]

    async def gloss_for(self, index: int, ctx: SignContext, d, alive, timings: dict):
        """The prepared gloss for a sentence; made now (and kept) when the job has not reached it yet."""
        if index in self.glossed:
            return self.glossed[index]
        s = self.sentences[index]
        if s.status == "working":          # the job is translating it right now: wait for that
            ev = self._waiters.setdefault(index, asyncio.Event())
            await ev.wait()
            return self.glossed.get(index)
        s.status = "working"
        try:
            g = await gloss_utterance(self.deps, ctx, d, alive, timings)
        except Exception:
            s.status = "waiting"
            raise
        self._store(s, g)
        return g

    def _store(self, s, g) -> None:
        self.glossed[s.index] = g
        s.status = "done" if g is not None and not isinstance(g, dict) else "empty" if g is None else "failed"
        self.counters["done" if s.status == "done" else s.status] += 1
        ev = self._waiters.pop(s.index, None)
        if ev:
            ev.set()

    async def _run(self) -> None:
        from .captions import span, text_delivery
        try:
            self.phase = "signing"
            self.audio_ms = float(self.captions.words[-1].end_ms) if self.captions.words else 0.0
            self.sentences = [Sentence(i, span(g)) for i, g in enumerate(self.groups)]
            if not self.sentences:
                raise PrepareError("no_speech")
            while not self.closed:
                s = next(iter(self._order()), None)
                if s is None:
                    break
                d = text_delivery(self.groups[s.index], f"c{s.index + 1}")
                s.status = "working"
                timings: dict[str, float] = {}
                try:
                    g = await gloss_utterance(self.deps, self.ctx, d, lambda: not self.closed, timings)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    g = {"outcome": "failed"}
                if self.closed:
                    return
                self._store(s, g)
            if not self.closed:
                self.phase = "complete"
        except asyncio.CancelledError:
            raise
        except PrepareError as exc:
            self.phase, self.error = "failed", exc.category
        except Exception as exc:
            self.phase, self.error = "failed", type(exc).__name__
        finally:
            for ev in self._waiters.values():   # nobody waits forever on a sentence this job will not finish
                ev.set()

