"""Loopback speech-to-sign service (contract v1: live audio streams in, slg-motion/1 handoffs out).

Adapted from kirosign generation-service/app.py (MIT-0). The v0 caption/recorded-video routes were left
behind (their WLASL clips are non-commercial); settings come from config.py.
"""
from __future__ import annotations
import asyncio
import contextlib
import hmac
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, HTMLResponse
from generator import LocalGenerator
import config
from voice.stream import AudioStream, Dependencies, Rehearsal, decode_chunk
from voice.prepare import VIDEO_ID, CaptionPrepareJob, PrepareJob, download_audio, downloader_available
from voice.captions import CaptionError, parse as parse_captions

MAX_STREAMS = 4
STREAM_IDLE_S = 900
LOOPBACK_ORIGIN = re.compile(r"http://(127\.0\.0\.1|localhost):\d{1,5}")

ERRORS = {"invalid_request":(400,False),"unauthorized":(401,False),"forbidden_origin":(403,False),"session_not_found":(404,False),
    "session_closed":(410,False),"model_provider_error":(502,True),"model_provider_timeout":(504,True),
    "config_error":(503,False),"internal":(500,False)}
def error(category, message=None):
    status,retry = ERRORS[category]
    return JSONResponse({"error":{"category":category,"retryable":retry,"message":message or category}},status_code=status)

def create_app(generator=None, allowed_origin=None, timeout=120, recogniser=None,
               translator=None, rehearsal_dir=None, embedder="auto", warm=False, motion_library=None, signir=None,
               page_origins=None, fetch_audio=download_audio, prepare=None, access_token=None):
    if embedder == "auto":
        from voice.speakers import Embedder
        embedder = Embedder()
        embedder = embedder if embedder.available else None
    generator = generator or LocalGenerator()
    allowed_origin = allowed_origin or config.load().get("extensionOrigin", "")
    # One origin, or several separated by commas: a hosted server can allow both the unpacked build's ID and the
    # Chrome Web Store listing's ID, which the store assigns itself.
    extension_origins = [o.strip() for o in allowed_origin.split(",") if o.strip()]
    if not extension_origins or not all(o.startswith("chrome-extension://") for o in extension_origins):
        raise ValueError("Set extensionOrigin in pipeline/config.json to the extension's chrome-extension:// origin")
    # Local web pages allowed besides the extension (the live demo page). Loopback http origins only.
    pages = config.load().get("pageOrigins", []) if page_origins is None else page_origins
    for o in pages:
        if not LOOPBACK_ORIGIN.fullmatch(o):
            raise ValueError(f"pageOrigins accepts only http://127.0.0.1:<port> or http://localhost:<port>, not {o!r}")
    allowed = {*extension_origins, *pages}
    # A hosted server also needs a shared token (deploy/aws/README.md): the Origin check alone stops browsers, not scripts.
    token = (config.load().get("accessToken") or "") if access_token is None else access_token
    # Whole-video preparation downloads YouTube audio: a demo-only stand-in (voice/prepare.py). Off with
    # "prepare": false in config.json.
    prepare_enabled = config.load().get("prepare", True) is not False if prepare is None else prepare
    # Preparation from the captions the viewer's browser sends (voice/captions.py): nothing is downloaded, so it
    # also works on a hosted server. Off with "captionPrepare": false.
    captions_enabled = config.load().get("captionPrepare", True) is not False
    streams: dict[str, AudioStream] = {}
    jobs: dict[str, PrepareJob] = {}             # whole-video preparation (voice/prepare.py), by job id
    rehearsal = Rehearsal(Path(rehearsal_dir) if rehearsal_dir else Path(__file__).resolve().parent / "rehearsal")
    voice_deps: dict = {}

    def deps():
        if not voice_deps:
            from voice.asr import ParakeetRecogniser
            from voice.translate import Translator
            from voice.motion import MotionLibrary
            from voice.signir_client import SignIRClient
            library = motion_library if motion_library is not None else MotionLibrary()
            if library.available:
                # Plan timing comes from the recorded motion the avatar will play.
                duration = library.duration_ms
                available = lambda g: library.resolve(g).kind != "missing"
                # For the best-of-several pick: a recorded or hand-made sign, not a fingerspelled word.
                playable = lambda g: library.resolve(g).kind in ("clip", "procedural")
            else:
                duration = lambda g: None
                available = lambda g: False   # no motion library: every sign is reported missing
                playable = None
            from voice.plan import PlanParameters
            gloss_cfg = config.load().get("gloss", {})
            # Consecutive interpreting (D3): signs follow each other at a steady pace instead of waiting
            # for their English words, and recorded signs are not dropped or squeezed to fit.
            params = PlanParameters(anchor_to_words=False, drop_to_fit=False)
            voice_deps["d"] = Dependencies(
                recogniser=recogniser or ParakeetRecogniser(),
                translator=translator or Translator(generator, plain_rules=bool(gloss_cfg.get("plainRules"))),
                duration=duration, available=available, params=params,
                compute_lock=asyncio.Lock(), embedder=embedder,
                motion=library if library.available else None,
                signir=signir if signir is not None else SignIRClient(),
                choose=gloss_cfg.get("choose"), playable=playable)
        return voice_deps["d"]
    async def reap():
        while True:
            await asyncio.sleep(30)
            now = time.monotonic()
            for sid in list(streams):
                if now-streams[sid].touched>STREAM_IDLE_S:
                    await streams.pop(sid).close()
            for jid in list(jobs):
                if now-jobs[jid].touched>STREAM_IDLE_S:
                    await jobs.pop(jid).close()
    async def warm_up():
        """Load the recogniser, speaker model and Gemma before the first viewer needs them."""
        import numpy as np
        from voice.delivery import Delivery, WordDelivery
        d = deps()
        with contextlib.suppress(Exception):
            await asyncio.to_thread(d.recogniser.transcribe, np.zeros(16000, dtype=np.float32))
        if d.embedder is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(d.embedder.embed, np.zeros(16000, dtype=np.float32))
        probe = Delivery("warm", 0, 500, "s0", 0.0, "normal", 0.0, 4.5, 1.0, 0.0, 0.0, "level", 0.0, 1.0, False,
                         [WordDelivery(0, "Hello.", 0, 400, 2, False, False)], [], [], {})
        with contextlib.suppress(Exception):
            await d.translator.translate("live:warmup", probe)
        if d.signir is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(d.signir.facts, "Hello.")
        app.state.warm = True

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(reap())
        warm_task = asyncio.create_task(warm_up()) if warm else None
        yield
        if warm_task:
            warm_task.cancel()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        for sid in list(streams): await streams.pop(sid).close()
        for jid in list(jobs): await jobs.pop(jid).close()
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.generator = generator

    @app.middleware("http")
    async def boundary(request, call_next):
        if request.url.path not in ("/health", "/"):
            if request.headers.get("origin") not in allowed:
                return error("forbidden_origin")
            if token and request.method != "OPTIONS" and not hmac.compare_digest(
                    request.headers.get("x-slg-token", "").encode(), token.encode()):
                return error("unauthorized")
        try: length=int(request.headers.get("content-length","0") or "0")
        except ValueError: return error("invalid_request")
        if length > 2_000_000:
            return error("invalid_request", "Request too large")
        if request.method == "OPTIONS":
            return Response(status_code=204,headers={"Access-Control-Allow-Origin":request.headers["origin"],
                "Access-Control-Allow-Methods":"GET, POST, DELETE, OPTIONS","Access-Control-Allow-Headers":"content-type,x-slg-session-key,x-slg-token"})
        response = await call_next(request)
        if request.headers.get("origin") in allowed:
            response.headers["Access-Control-Allow-Origin"] = request.headers["origin"]
            response.headers["Vary"] = "Origin"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health")
    async def health():
        return {"status":"ok","mode":generator.info()["mode"],
                "activeStreams":len(streams),"activePrepares":len(jobs),"modelsWarm":bool(getattr(app.state,"warm",False)),
                # Goes up while somebody is served (audio heard, sentences prepared): a paused, forgotten tab keeps its
                # stream open but adds nothing, so the hosted server can still switch itself off (setup-server.sh).
                "work":sum(s.counters["chunks"] for s in streams.values())+sum(j.status()["finished"] for j in jobs.values()),
                # Counts only: no stream ids, audio or text.
                "streams":[{k:v for k,v in s.status().items() if k!="epoch"} for s in streams.values()]}

    # ---- contract v1: live audio streams (design section 2) ----
    @app.get("/v1/info")
    @app.post("/v1/info")
    async def info_v1():
        base = generator.info()
        d = deps()
        recipients = [{**r, "receives": ["video_audio" if x == "caption_text" and r["role"] == "generation_service" else
                       "recognised_text" if x == "caption_text" else x for x in r["receives"]]}
                      for r in base.get("recipients", [])]
        return {"contractVersion": "1", "mode": base.get("mode"), "recipients": recipients,
                "recogniser": getattr(d.recogniser, "name", "unknown"),
                "motion": d.motion.info() if d.motion is not None else {"available": False},
                "signir": {"available": bool(d.signir and d.signir.available), "scorer": getattr(d.signir, "scorer", None)},
                "prepare": {"available": prepare_enabled and fetch_audio is not None and (fetch_audio is not download_audio or downloader_available()),
                            "captions": captions_enabled},
                "translation": {**base.get("generation", {}), **(d.translator.info() if hasattr(d.translator, "info") else {}),
                                "choose": d.choose if (d.choose or {}).get("mode", "off") != "off" else None},
                "prompts": base.get("prompts", [])}

    async def body_json(request):
        raw = await request.body()
        if len(raw) > 2_000_000:
            raise ValueError("too large")
        return json.loads(raw) if raw else {}

    @app.post("/v1/streams")
    async def open_stream(request: Request):
        try:
            body = await body_json(request)
            assert set(body) <= {"videoKey", "keepRehearsal", "prepareJobId"} and isinstance(body.get("videoKey"), str)
            assert 0 < len(body["videoKey"]) <= 200 and isinstance(body.get("keepRehearsal", False), bool)
            assert isinstance(body.get("prepareJobId", ""), str)
        except (ValueError, AssertionError, TypeError):
            return error("invalid_request")
        if len(streams) >= MAX_STREAMS:
            return error("config_error", "Too many active streams")
        # With a caption job for the same video, the stream signs its sentences with the prepared glosses.
        guide = jobs.get(body.get("prepareJobId", ""))
        if not isinstance(guide, CaptionPrepareJob) or guide.video_key != body["videoKey"]:
            guide = None
        sid = str(uuid.uuid4())
        streams[sid] = AudioStream(sid, body["videoKey"], deps(), rehearsal, body.get("keepRehearsal", False), guide)
        return JSONResponse({"streamId": sid}, status_code=201)

    @app.post("/v1/streams/{sid}/audio")
    async def stream_audio(sid: str, request: Request):
        s = streams.get(sid)
        if s is None: return error("session_not_found")
        try:
            seq, v0, v1, pcm = decode_chunk(await body_json(request))
        except (ValueError, TypeError, KeyError):
            return error("invalid_request")
        await s.push(seq, v0, v1, pcm)
        return Response(status_code=204)

    @app.post("/v1/streams/{sid}/reset")
    async def stream_reset(sid: str, request: Request):
        s = streams.get(sid)
        if s is None: return error("session_not_found")
        try:
            body = await body_json(request)
            v = body.get("videoTimeMs")
            assert set(body) <= {"videoTimeMs"} and isinstance(v, (int, float)) and v >= 0
        except (ValueError, AssertionError, TypeError):
            return error("invalid_request")
        s.reset(float(v))
        return Response(status_code=204)

    # POST as well as GET: Chromium sends no Origin header on an extension's GET requests,
    # and every route here requires the exact extension Origin.
    @app.get("/v1/streams/{sid}/plans")
    @app.post("/v1/streams/{sid}/plans")
    async def stream_plans(sid: str, request: Request, after: int = 0):
        s = streams.get(sid)
        if s is None: return error("session_not_found")
        if request.method == "POST":
            try:
                body = await body_json(request)
                assert set(body) <= {"after"} and isinstance(body.get("after", 0), int) and body.get("after", 0) >= 0
                after = body.get("after", 0)
            except (ValueError, AssertionError, TypeError):
                return error("invalid_request")
        return {"plans": s.plans_after(after), "status": s.status()}

    @app.post("/v1/rehearsal")
    async def rehearsal_lookup(request: Request):
        try:
            body = await body_json(request)
            assert set(body) == {"videoKey", "fromMs", "toMs"} and isinstance(body["videoKey"], str)
            assert all(isinstance(body[k], (int, float)) for k in ("fromMs", "toMs"))
        except (ValueError, AssertionError, TypeError):
            return error("invalid_request")
        return {"plans": rehearsal.get(body["videoKey"], body["fromMs"], body["toMs"])}

    # ---- whole-video preparation (voice/prepare.py): download the audio once, sign it all in the background ----
    @app.post("/v1/prepare")
    async def open_prepare(request: Request):
        try:
            body = await body_json(request)
            assert set(body) <= {"videoKey", "videoId", "keepRehearsal", "fromMs", "captions"}
            assert isinstance(body.get("videoKey"), str) and 0 < len(body["videoKey"]) <= 200
            assert isinstance(body.get("videoId"), str) and VIDEO_ID.fullmatch(body["videoId"])
            assert isinstance(body.get("keepRehearsal", False), bool)
            assert isinstance(body.get("fromMs", 0), (int, float)) and body.get("fromMs", 0) >= 0
            captions = parse_captions(body["captions"]) if "captions" in body else None
        except (ValueError, AssertionError, TypeError, CaptionError):
            return error("invalid_request")
        if captions is not None and not captions_enabled:
            return error("config_error", "Preparation from captions is turned off")
        if captions is None and (not prepare_enabled or fetch_audio is None):
            return error("config_error", "Whole-video preparation is turned off")
        kind = CaptionPrepareJob if captions is not None else PrepareJob
        for jid, j in jobs.items():          # the same video again (another tab, or a reload): share the job
            if j.video_key == body["videoKey"] and type(j) is kind and j.phase != "failed" and not j.closed:
                j.seek(body.get("fromMs", 0))
                return JSONResponse({"jobId": jid}, status_code=201)
        if len(jobs) >= MAX_STREAMS:
            oldest = min(jobs, key=lambda k: jobs[k].touched)
            await jobs.pop(oldest).close()
        jid = str(uuid.uuid4())
        if captions is not None:
            jobs[jid] = CaptionPrepareJob(jid, body["videoKey"], captions, deps(), rehearsal,
                                          body.get("keepRehearsal", False), body.get("fromMs", 0))
        else:
            jobs[jid] = PrepareJob(jid, body["videoKey"], body["videoId"], deps(), rehearsal,
                                   body.get("keepRehearsal", False), body.get("fromMs", 0), fetch_audio)
        return JSONResponse({"jobId": jid}, status_code=201)

    @app.post("/v1/prepare/{jid}/status")
    async def prepare_status(jid: str, request: Request):
        j = jobs.get(jid)
        if j is None: return error("session_not_found")
        try:
            body = await body_json(request)
            assert set(body) <= {"after", "positionMs"}
            after, pos = body.get("after", 0), body.get("positionMs")
            assert isinstance(after, int) and after >= 0
            assert pos is None or (isinstance(pos, (int, float)) and pos >= 0)
        except (ValueError, AssertionError, TypeError):
            return error("invalid_request")
        if pos is not None:
            j.seek(pos)
        return {"plans": j.plans_after(after), "status": j.status()}

    @app.delete("/v1/prepare/{jid}")
    async def close_prepare(jid: str):
        j = jobs.pop(jid, None)
        if j: await j.close()
        return Response(status_code=204)

    @app.delete("/v1/streams/{sid}")
    async def close_stream(sid: str):
        s = streams.pop(sid, None)
        if s: await s.close()
        return Response(status_code=204)

    @app.get("/", response_class=HTMLResponse)
    async def home():
        where = ("Audio is processed on this GenSL server and kept in memory only." if config.load().get("publicUrl")
                 else "Audio is processed on this computer and kept in memory only. No paid API is needed.")
        return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
        <title>Sign Lang Gen · Local demo</title>
        <style>body{font:18px/1.6 system-ui;background:#121018;color:#f4efff;max-width:760px;margin:64px auto;padding:24px}a{color:#d7bcff}h1{line-height:1.2}small{color:#c8bed3}.button{display:inline-block;background:#7540bc;color:white;padding:12px 22px;border-radius:10px;text-decoration:none;font-weight:650}.card{border:1px solid #51425f;border-radius:14px;padding:20px;margin:28px 0}</style>
        <small>Sign Lang Gen · Local demo</small><h1>ASL signing from any YouTube video's audio</h1>
        <p>Your local service is ready. Open any YouTube video with speech and choose <b>Enable signing</b>.</p>
        <p><a class="button" href="https://www.youtube.com/watch?v=31y2Bq1RYQA">Open an example video</a></p>
        <div class="card"><b>Get started</b><ol><li>Choose Enable signing on the video.</li><li>Review the audio disclosure and choose Allow.</li><li>Play the video. Each sentence is signed by the avatar as soon as it is translated, a few seconds after it is spoken.</li></ol>
        <p>Drag the overlay to move it. Use the lower-right handle to resize. "Why this signing?" shows what was heard and how the voice shaped the signing. Settings can withdraw audio consent, or keep rehearsal results so a replay signs in sync with speech.</p></div>
        <p>""" + where + """</p>
        <p><small>Experimental. The avatar knows only a few hand-made signs so far; translation and the voice-to-signing rules have not been reviewed by Deaf signers.</small></p></html>"""

    return app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(warm=True), host=os.getenv("SLG_HOST", "127.0.0.1"), port=int(os.getenv("SLG_PORT", "8788")), access_log=False)
