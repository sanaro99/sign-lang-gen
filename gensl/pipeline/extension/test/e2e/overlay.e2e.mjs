// End-to-end check of the built extension on a stand-in YouTube page, with a stand-in local service.
//
//   npm run build && node test/e2e/overlay.e2e.mjs [--shots <dir>]
//
// Loads dist/dev into Chromium, serves a page shaped like YouTube's player (same element classes) at
// https://www.youtube.com/watch?v=..., and answers the service's endpoints from test/fixtures. Checks:
// the ASL button sits in the player bar beside CC; consent; the window starts as the signer only
// (see-through, clicks pass to the video except on the signer); dragging the signer moves it; a click
// opens the full window and it closes again; the spot is remembered relative to the player; a plan
// arrives and is signed. The page is served with YouTube's own script rules (CSP), and any feature Chrome
// reports as deprecated (such as the old ScriptProcessorNode) fails the run. The overlay's shadow root is closed, so elements are found through the
// DevTools protocol (which can see closed roots) and clicked with real mouse events.
import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { mkdir, readFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { buildExtension } from '../../scripts/build.mjs';

const root = path.resolve(import.meta.dirname, '../..');
const { values } = parseArgs({ options: { shots: { type: 'string' }, headed: { type: 'boolean' }, fallback: { type: 'boolean' }, captions: { type: 'boolean' }, wake: { type: 'boolean' }, steady: { type: 'boolean' } } });
// Normal run: the service prepares the whole video (download, then sign in the background).
// --fallback: the download fails, so the extension listens to the audio as it plays instead.
// --captions: the player has captions; they are sent ahead, and the live audio decides when each sentence is signed.
// --wake: a build for a hosted server that is switched off: turning ASL on switches it on, then the normal run follows.
// --steady: signing goes on through full screen, scrolling, a new video opened while paused, and the avatar's page loading again.
const WAKE = !!values.wake, STEADY = !!values.steady;
const SERVICE = WAKE ? 'https://server.example' : 'http://127.0.0.1:8788', WAKE_URL = 'https://wake.example';
const userDir = path.join(os.tmpdir(), 'slg-e2e-' + process.pid);
const ext = WAKE
  ? (await buildExtension({ flavor: 'dev', outRoot: userDir + '-ext', serviceUrl: SERVICE, accessToken: 'e2e-token', wakeUrl: WAKE_URL })).outDir
  : path.join(root, 'dist/dev');
const FALLBACK = !!values.fallback || STEADY;
const CAPTIONS = !!values.captions;
const LIVE = FALLBACK || CAPTIONS;     // plans come from the live stream
const shots = values.shots ? path.resolve(values.shots) : null;
if (shots) await mkdir(shots, { recursive: true });
const fixture = JSON.parse(await readFile(path.join(root, 'test/fixtures/service-v1.json'), 'utf8'));
const STREAM = '0b6c2f5e-7a1d-4c3e-9f00-1234567890ab';
const CAPTION_JOB = '7d1e4a2b-3c5f-4e6a-8b9c-0123456789cd';

// --- a short clip: 30 s of a quiet tone, so the video plays and has audio
function wav(seconds = 30, rate = 16000) {
  const n = seconds * rate, buf = Buffer.alloc(44 + n * 2);
  buf.write('RIFF', 0); buf.writeUInt32LE(36 + n * 2, 4); buf.write('WAVEfmt ', 8); buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); buf.writeUInt16LE(1, 22); buf.writeUInt32LE(rate, 24); buf.writeUInt32LE(rate * 2, 28);
  buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34); buf.write('data', 36); buf.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) buf.writeInt16LE(Math.round(Math.sin(i / rate * 2 * Math.PI * 220) * 3000), 44 + i * 2);
  return buf;
}
const CLIP = wav(STEADY ? 240 : 30);

const PAGE = `<!doctype html><html><head><meta charset="utf-8"><title>Stand-in YouTube</title><style>
body{margin:0;background:#0f0f0f;font:14px Roboto,Arial,sans-serif;color:#fff}
#movie_player{position:relative;width:1100px;height:619px;margin:56px 0 0 40px;overflow:hidden;
 background:linear-gradient(160deg,#87b5e8 0%,#cfe3f5 38%,#e9d9a8 62%,#6c8b4a 63%,#3f5a2a 100%)}
#movie_player::after{content:'';position:absolute;left:120px;top:190px;width:300px;height:230px;border-radius:50% 50% 8px 8px;background:#2d3f55;opacity:.85}
video{position:absolute;inset:0;width:100%;height:100%;opacity:0}
.ytp-chrome-bottom{position:absolute;left:12px;right:12px;bottom:0;height:48px;display:flex;align-items:center;justify-content:space-between;
 background:linear-gradient(#0000,#0009)}
.ytp-progress{position:absolute;left:0;right:0;top:-4px;height:4px;background:#fff4}.ytp-progress i{display:block;width:22%;height:100%;background:#f00}
.ytp-left-controls,.ytp-right-controls{display:flex;align-items:center;height:100%}
.ytp-button{width:48px;height:48px;border:0;background:none;color:#fff;padding:0;cursor:pointer;font:500 13px Roboto,Arial}
.ytp-time{margin-left:8px;font-size:13px}
</style></head><body>
<div id="movie_player" class="html5-video-player">
 <video src="/e2e/clip.wav" preload="auto"></video>
 <div class="ytp-chrome-bottom"><div class="ytp-progress"><i></i></div>
  <div class="ytp-left-controls"><button class="ytp-button ytp-play-button" aria-label="Play">▶</button><span class="ytp-time">0:07 / 0:30</span></div>
  <div class="ytp-right-controls">
   <button class="ytp-button ytp-autonav-toggle-button" aria-label="Autoplay">⏵⏵</button>
   <button class="ytp-button ytp-subtitles-button" aria-label="Subtitles"><svg viewBox="0 0 36 36" width="100%" height="100%"><rect x="7" y="11" width="22" height="14" rx="2" fill="none" stroke="#fff" stroke-width="2"/><text x="18" y="21.4" text-anchor="middle" fill="#fff" font-size="8" font-weight="700" font-family="Arial">CC</text></svg></button>
   <button class="ytp-button ytp-settings-button" aria-label="Settings">⚙</button>
   <button class="ytp-button ytp-size-button" aria-label="Theater mode">▭</button>
   <button class="ytp-button ytp-fullscreen-button" aria-label="Full screen">⛶</button>
  </div></div>
</div>
<h2 style="margin:14px 40px;padding-bottom:2400px">Stand-in video page</h2>
</body></html>`;

// YouTube's own script rules (the enforced Content-Security-Policy headers of a watch page, December 2026).
const YT_CSP = [
  "script-src 'unsafe-eval' 'self' 'unsafe-inline' https://www.google.com https://*.youtube.com https://*.google.com https://*.gstatic.com https://youtube.com https://www.youtube.com https://*.googleapis.com",
  "base-uri 'self';object-src 'none';script-src 'report-sample' 'nonce-e2e' 'unsafe-inline' 'strict-dynamic' https: http: 'unsafe-eval'",
  "require-trusted-types-for 'script'",
].join(', ');
// A speech-recognition caption track in YouTube's json3 format: one cue with word times.
const JSON3 = { events: [{ tStartMs: 400, dDurationMs: 1200, segs: [{ utf8: 'where' }, { utf8: ' is', tOffsetMs: 300 }, { utf8: ' the', tOffsetMs: 600 }, { utf8: ' library?', tOffsetMs: 800 }] }] };
// Stand-in for the player's own API (YouTube's page code), in the page itself: turning captions on loads them.
function fakePlayerApi() {
  addEventListener('DOMContentLoaded', () => {
    const p = document.getElementById('movie_player');
    p.getVideoData = () => ({ video_id: 'dQw4w9WgXcQ' });
    p.getPlayerResponse = () => ({ captions: { playerCaptionsTracklistRenderer: { captionTracks: [{ languageCode: 'en', kind: 'asr', vssId: 'a.en' }] } } });
    p.loadModule = () => {};
    p.setOption = (m, o, v) => { if (m === 'captions' && o === 'track') void fetch(`/api/timedtext?v=dQw4w9WgXcQ&lang=${v.languageCode}&kind=asr&fmt=json3&pot=x`); };
  });
}

// --- stand-in service
// The plan arrives after this many polls (about 0.4 s each), like a slow laptop translating a sentence.
const PLAN_AT = 30;
let polls = 0, audioChunks = 0;
// The sentence is held back until the avatar has loaded: on a slow machine it was signed first, and the note checked below was gone.
let avatarUp = false;
const toSign = [];                       // --steady: sentences the test hands to the live stream
let steadySeq = 0;
let wakes = 0, infoAsked = 0;            // --wake: the server answers the second time it is asked after being switched on
// Whole-video preparation, driven by the test: a plan is sent and the job finishes when the test says so.
let prepPolls = 0, sendPlan = false, finishPrep = false, planSent = false;
let sentCaptions = null, streamGuide = null;   // what the extension sent: the caption track, and the job its stream follows
async function service(route) {
  const req = route.request(), url = new URL(req.url()), p = url.pathname;
  const json = (status, body) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });
  if (WAKE && p === '/v1/info' && (wakes === 0 || ++infoAsked < 2)) return route.abort('connectionrefused');
  if (req.method() === 'OPTIONS') return route.fulfill({ status: 204 });
  if (p === '/v1/prepare' && req.method() === 'POST') {
    const b = JSON.parse(req.postData() || '{}');
    if (b.captions) sentCaptions = b.captions;
    return json(201, { jobId: b.captions ? CAPTION_JOB : STREAM });
  }
  if (p.startsWith('/v1/prepare/') && p.endsWith('/status')) {
    prepPolls++;
    const b = JSON.parse(req.postData() || '{}'), at = b.positionMs ?? 0;
    if (p.includes(CAPTION_JOB)) return json(200, { plans: [], status: { phase: prepPolls < 3 ? 'signing' : 'complete', error: null, total: 4, finished: prepPolls < 3 ? 2 : 4,
      readyUntilMs: null, durationMs: 30000 } });
    if (FALLBACK) return json(200, { plans: [], status: { phase: prepPolls < 3 ? 'downloading' : 'failed', error: prepPolls < 3 ? null : 'download_failed', total: 0, finished: 0, readyUntilMs: at, durationMs: null } });
    const phase = prepPolls < 4 ? 'downloading' : finishPrep ? 'complete' : 'signing';
    const plans = sendPlan && !planSent ? [{ ...fixture.plan, seq: 1, videoStartMs: at + 2500, videoEndMs: at + 4000 }] : [];
    if (plans.length) planSent = true;
    return json(200, { plans, status: { phase, error: null, total: phase === 'downloading' ? 0 : 4, finished: phase === 'complete' ? 4 : phase === 'signing' ? 3 : 0,
      readyUntilMs: phase === 'complete' ? null : at + (phase === 'signing' ? 75000 : 0), durationMs: phase === 'downloading' ? null : 600000 } });
  }
  if (p.startsWith('/v1/prepare/') && req.method() === 'DELETE') return route.fulfill({ status: 204 });
  if (p === '/v1/rehearsal') return json(200, { plans: [] });
  if (p === '/v1/info' && STEADY) await new Promise(ok => setTimeout(ok, 1000));      // a server far away
  if (p === '/v1/info') return json(200, { ...fixture.info, prepare: { available: true, captions: CAPTIONS }, recipients: fixture.info.recipients.map(r => r.role === 'generation_service' ? { ...r, origin: SERVICE } : r) });
  if (p === '/v1/streams' && req.method() === 'POST') { streamGuide = JSON.parse(req.postData() || '{}').prepareJobId ?? null; return json(201, { streamId: STREAM }); }
  if (p.endsWith('/audio')) { audioChunks++; return route.fulfill({ status: 204 }); }
  if (p.endsWith('/reset')) return route.fulfill({ status: 204 });
  if (p.endsWith('/plans')) {
    if (avatarUp || polls < PLAN_AT - 10) polls++;
    if (STEADY) return json(200, { plans: toSign.splice(0), status: { epoch: 0, pending: 0, bufferedMs: 0, chunks: audioChunks, utterances: 1, plans: 1 } });
    const after = JSON.parse(req.postData() || '{}').after ?? 0;
    const status = { epoch: 0, pending: polls < PLAN_AT ? 1 : 0, bufferedMs: 0, chunks: audioChunks, utterances: 1, plans: polls >= PLAN_AT ? 1 : 0 };
    const plans = polls >= PLAN_AT && after < 1 ? [{ ...fixture.plan, seq: 1, videoStartMs: 500, videoEndMs: 1400 }] : [];
    return json(200, { plans, status });
  }
  if (p.startsWith('/v1/streams/') && req.method() === 'DELETE') return route.fulfill({ status: 204 });
  return route.fulfill({ status: 404 });
}

const exe = process.env.SLG_CHROMIUM || undefined;   // a Chromium other than Playwright's own, if set
const context = await chromium.launchPersistentContext(userDir, {
  channel: 'chromium', headless: !values.headed, executablePath: exe,
  viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, '--autoplay-policy=no-user-gesture-required',
    '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});
const DONE = Symbol('done');              // ends the --steady run early
const step = (m) => console.log('·', m);

/**
 * Two sentences are handed over, something happens while the first is signed, and the second must follow as soon as
 * the first can have ended. When the avatar loses a sentence, the second only comes after the 15 s safety limit.
 */
async function steady({ page, find, textOf, until }) {
  const planned = fixture.plan.motion.durationMs, problems = [], lost = [];
  page.on('console', m => { if (/did not finish a sentence/.test(m.text())) lost.push(m.text()); });
  let loads = 0;
  page.on('framenavigated', f => { if (/avatar\.html/.test(f.url())) loads++; });
  const shown = async (text) => { for (const n of await find((tag) => tag === 'dd', { all: true })) if ((await textOf(n)) === text) return true; return false; };
  const hand = (text) => { const now = Math.round(videoAt()); toSign.push({ ...fixture.plan, seq: ++steadySeq, utteranceId: 's' + steadySeq, english: text, videoStartMs: now, videoEndMs: now + 900 }); };
  let t0 = Date.now(); const videoAt = () => Date.now() - t0;
  async function through(name, act, extra = 6000) {
    const a = `${name}: first`, b = `${name}: second`;
    hand(a);
    await until(() => shown(a), `the first sentence (${name})`, 25000);
    await page.waitForTimeout(700);
    await act();
    const at = Date.now(); hand(b);
    const ok = await until(() => shown(b), 'it', planned + extra).then(() => true, () => false);
    const took = ((Date.now() - at) / 1000).toFixed(1);
    if (ok) step(`${name}: the next sentence was signed ${took} s later`);
    else { problems.push(`${name}: the next sentence was not signed within ${took} s`); console.log('  ✗', problems.at(-1)); await until(() => shown(b), 'the safety limit', 30000).catch(() => {}); }
    await page.waitForTimeout(planned + 1500);
  }
  const player = () => page.evaluate(() => document.getElementById('movie_player').requestFullscreen());
  await through('full screen on', player);
  await through('full screen off', () => page.evaluate(() => document.exitFullscreen()));
  assert.equal(loads, 0, 'the avatar is not loaded again when full screen starts or ends');
  await through('page scrolled down', () => page.evaluate(() => scrollTo(0, 1800)));
  await page.evaluate(() => scrollTo(0, 0));
  // Another video is opened while this one is paused: YouTube swaps the address and the player's video, without a page load.
  await page.evaluate(() => document.querySelector('video').pause());
  await page.waitForTimeout(600);
  await page.evaluate(() => {
    history.pushState({}, '', '/watch?v=aaaaaaaaaaa'); dispatchEvent(new Event('yt-navigate-finish'));
    setTimeout(() => { const v = document.querySelector('video'); v.currentTime = 0; void v.play(); }, 500);   // while the service is still being asked
  });
  await page.waitForTimeout(3000);
  await through('new video opened while paused', async () => {});
  // A browser without moveBefore loads the avatar again when its window is moved in the page.
  await through('avatar loaded again', () => page.$eval('[data-slg-overlay]', n => n.parentElement.append(n)), 30000);
  assert.equal(loads, 1);
  assert.deepEqual(problems, []);
  assert.deepEqual(lost, [], 'no sentence was lost');
  console.log('PASS: extension e2e on the stand-in YouTube page (signing goes on)');
}
try {
  await context.route(SERVICE + '/**', service);
  await context.route(WAKE_URL + '/**', route => {
    const req = route.request();
    assert.equal(req.method(), 'POST'); assert.equal(req.headers()['x-slg-token'], 'e2e-token'); assert.equal(req.postData(), null);
    wakes++;
    return route.fulfill({ status: 200, contentType: 'application/json', body: '{"state":"pending"}' });
  });
  await context.route('https://www.youtube.com/**', route => {
    const u = new URL(route.request().url());
    if (u.pathname === '/e2e/clip.wav') return route.fulfill({ status: 200, contentType: 'audio/wav', body: CLIP });
    if (u.pathname === '/api/timedtext') return route.fulfill({ status: 200, contentType: 'application/json', body: CAPTIONS ? JSON.stringify(JSON3) : '' });
    return route.fulfill({ status: 200, contentType: 'text/html', headers: { 'content-security-policy': YT_CSP }, body: PAGE });
  });
  let [sw] = context.serviceWorkers();
  sw ??= await context.waitForEvent('serviceworker');
  if (CAPTIONS) await context.addInitScript(fakePlayerApi);
  const page = await context.newPage();
  // Deprecated features fail the run: Chrome's own reports (the old ScriptProcessorNode, for one) and library
  // warnings such as three.js's "THREE.Clock ... deprecated" from the avatar frame.
  const deprecated = [];
  page.on('console', m => {
    if (m.type() !== 'error' && m.type() !== 'warning') return;
    console.log(`  [page ${m.type()}]`, m.text());
    if (/deprecated/i.test(m.text())) deprecated.push(m.text());
  });
  const log = await context.newCDPSession(page);
  log.on('Log.entryAdded', ({ entry }) => { if (entry.source === 'deprecation') deprecated.push(entry.text); });
  await log.send('Log.enable');
  await page.goto('https://www.youtube.com/watch?v=dQw4w9WgXcQ');

  const cdp = await context.newCDPSession(page);
  /** Every element in the page, closed shadow roots included, found by a test on its attributes. */
  async function find(test, { all = false } = {}) {
    const { root: doc } = await cdp.send('DOM.getDocument', { depth: -1, pierce: true });
    const out = [];
    const walk = n => {
      const a = {}; for (let i = 0; i < (n.attributes?.length ?? 0); i += 2) a[n.attributes[i]] = n.attributes[i + 1];
      if (n.nodeName && test(n.nodeName.toLowerCase(), a)) out.push(n);
      for (const c of [...(n.children ?? []), ...(n.shadowRoots ?? []), ...(n.contentDocument ? [] : [])]) walk(c);
    };
    walk(doc);
    return all ? out : out[0] ?? null;
  }
  async function box(node) {
    const { model } = await cdp.send('DOM.getBoxModel', { backendNodeId: node.backendNodeId });
    const q = model.border; const xs = [q[0], q[2], q[4], q[6]], ys = [q[1], q[3], q[5], q[7]];
    const x = Math.min(...xs), y = Math.min(...ys);
    return { x, y, width: Math.max(...xs) - x, height: Math.max(...ys) - y };
  }
  async function visible(node) { try { const b = await box(node); return b.width > 0 && b.height > 0; } catch { return false; } }
  const byLabel = (label) => find((tag, a) => tag === 'button' && a['aria-label'] === label);
  const textOf = async (node) => {
    const { object } = await cdp.send('DOM.resolveNode', { backendNodeId: node.backendNodeId });
    return (await cdp.send('Runtime.callFunctionOn', { objectId: object.objectId, returnByValue: true, functionDeclaration: 'function(){return this.textContent}' })).result.value;
  };
  const pillText = async () => { const n = await find((tag, a) => tag === 'div' && a.class?.startsWith('pill')); return n && await visible(n) ? (await textOf(n)).replace(/Retry$/, '') : null; };
  const click = async (node) => { const b = await box(node); await page.mouse.click(b.x + b.width / 2, b.y + b.height / 2); };
  async function until(fn, what, ms = 60000) {
    const t0 = Date.now();
    for (;;) { const v = await fn(); if (v) return v; if (Date.now() - t0 > ms) throw new Error('Timed out waiting for ' + what); await page.waitForTimeout(250); }
  }
  const shot = async (name) => { if (shots) await page.screenshot({ path: path.join(shots, name + '.png') }); };

  // 1. The ASL button is in the player bar, just before CC.
  const asl = await page.waitForSelector('#movie_player .ytp-right-controls [data-slg-button]', { timeout: 15000 });
  const order = await page.$$eval('#movie_player .ytp-right-controls > *', ns => ns.map(n => n.matches('[data-slg-button]') ? 'ASL' : n.className));
  assert.equal(order[order.indexOf('ASL') + 1], 'ytp-button ytp-subtitles-button', 'ASL button sits right before CC: ' + order.join(', '));
  assert.equal(await asl.getAttribute('aria-pressed'), 'false');
  assert.equal(await page.$('[data-slg-toggle]'), null, 'no floating fallback button when the player bar exists');
  step('ASL button is in the player bar, before CC');
  await shot('1-player-bar-off');

  // 2. Turn on -> consent -> allow.
  await asl.click();
  if (WAKE) {
    await until(async () => /Starting the signing server/.test(await pillText() ?? ''), 'the "server is starting" note', 20000);
    await shot('1b-server-starting');
    step('the server was off: it is switched on, and the note says it is starting');
  }
  const allow = await until(async () => { const n = await byLabel('Allow audio processing'); return n && await visible(n) ? n : null; }, 'the consent dialog');
  await shot('2-consent');
  await click(allow);
  assert.equal(await asl.getAttribute('aria-pressed'), 'true');
  step('consent shown and accepted');

  await page.evaluate(() => document.querySelector('video').play());
  const hit = await until(() => find((tag, a) => tag === 'button' && a.class === 'hit'), 'the signer hit area');
  const host = await page.$('[data-slg-overlay]');
  const hostBox = async () => page.$eval('[data-slg-overlay]', n => { const r = n.getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height }; });
  const player = await page.$eval('#movie_player', n => { const r = n.getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height }; });

  // 3. Starts compact, bottom-right inside the player, above the controls bar.
  let r = await hostBox();
  assert(r.x + r.width <= player.x + player.width && r.x + r.width > player.x + player.width - 40, 'starts at the right edge of the player');
  assert(r.y + r.height <= player.y + player.height - 48, 'starts above the controls bar');
  assert(!(await visible(await byLabel('Turn ASL signing off'))), 'window controls hidden while compact');
  // Clicks on the see-through part reach the video page, not the overlay.
  const passThrough = await page.evaluate(({ x, y }) => { const e = document.elementFromPoint(x, y); return e?.closest('[data-slg-overlay]') ? 'overlay' : e?.tagName; }, { x: r.x + 6, y: r.y + 6 });
  assert.notEqual(passThrough, 'overlay', 'the corner of the see-through window lets clicks through');
  step('starts as the signer only, see-through, at the bottom-right of the video');

  // 4. Wait for the avatar to report where the character is, and to sign the plan.
  if (CAPTIONS) {
    await until(async () => audioChunks > 0, 'audio to reach the service', 40000);
    assert(sentCaptions, 'the caption track was sent ahead');
    assert.equal(sentCaptions.kind, 'asr');
    assert.deepEqual(sentCaptions.cues, [{ startMs: 400, endMs: 1600, words: [[0, 'where'], [300, 'is'], [600, 'the'], [800, 'library?']] }]);
    assert.equal(streamGuide, CAPTION_JOB, 'the live stream follows the caption job');
    step(`captions sent ahead (${sentCaptions.cues.length} cue), and the live audio is listened to (${audioChunks} chunks so far)`);
    await until(async () => /captions|voice/.test(await pillText() ?? ''), 'the captions note under the signer', 20000);
  } else if (FALLBACK) {
    await until(async () => audioChunks > 0, 'audio to reach the service after the download failed', 40000);
    step(`download failed, so it listens as the video plays (${audioChunks} audio chunks so far)`);
    if (!STEADY) await until(async () => (await pillText()) !== null, 'the "translating" note under the signer', 20000);
  } else {
    await until(async () => /Getting the video|Ready up to/.test(await pillText() ?? ''), 'the preparing note', 20000);
    await until(async () => /Ready up to .* 75% prepared/.test(await pillText() ?? ''), 'the progress note', 20000);
    assert.equal(await asl.getAttribute('data-progress'), '', 'the ASL button shows progress');
    assert.match(await asl.evaluate(n => n.style.getPropertyValue('--slg-progress')), /^0\.75$/);
    assert.equal(audioChunks, 0, 'no live audio is sent while the whole video is prepared');
    step('the whole video is prepared in the background: progress on the button and under the signer, no live audio');
  }
  await until(async () => {             // the avatar has loaded and faded in
    const f = await find((tag, a) => tag === 'iframe' && a.title === 'ASL signing avatar');
    if (!f) return false;
    const { object } = await cdp.send('DOM.resolveNode', { backendNodeId: f.backendNodeId });
    const r = await cdp.send('Runtime.callFunctionOn', { objectId: object.objectId, returnByValue: true, functionDeclaration: 'function(){return getComputedStyle(this).opacity}' });
    return r.result.value === '1';
  }, 'the avatar to load', 120000);
  avatarUp = true;
  if (STEADY) { await steady({ page, find, textOf, until }); throw DONE; }
  await page.waitForTimeout(800);
  assert((await pillText()) !== null, 'the note under the signer is still showing after the avatar loaded');
  await shot(CAPTIONS ? '3-captions-listening' : FALLBACK ? '3-fallback-translating' : '3-compact-preparing');
  step('note shows under the signer: ' + await pillText());

  const hb0 = await box(hit);
  // 5. Drag the signer by his body to the left side of the video.
  const from = { x: hb0.x + hb0.width / 2, y: hb0.y + hb0.height / 2 };
  await page.mouse.move(from.x, from.y); await page.mouse.down();
  for (let i = 1; i <= 10; i++) await page.mouse.move(from.x - 64 * i, from.y - 8 * i);
  await page.mouse.up();
  const moved = await hostBox();
  assert(moved.x < r.x - 400, `dragging the signer moved the window (${r.x} -> ${moved.x})`);
  assert(!(await visible(await byLabel('Turn ASL signing off'))), 'a drag does not open the window');
  step('dragging the signer anywhere on his body moves him, and does not open the window');
  await shot('4-dragged-left');

  // 6. Click the signer: the full window opens in place; Hide closes it.
  const hb = await box(hit);
  const at = { x: Math.round(hb.x + hb.width / 2), y: Math.round(hb.y + hb.height * 0.4) };   // his chest
  await page.mouse.click(at.x, at.y);
  const off = await until(async () => { const n = await byLabel('Turn ASL signing off'); return n && await visible(n) ? n : null; }, 'the open window', 15000)
    .catch(async (e) => {
      // Say what was under the pointer, so a failure on CI can be read from the log alone.
      const { backendNodeId } = await cdp.send('DOM.getNodeForLocation', { x: at.x, y: at.y, includeUserAgentShadowDOM: true, ignorePointerEventsNone: false }).catch(() => ({}));
      const under = backendNodeId ? (await cdp.send('DOM.describeNode', { backendNodeId })).node : null;
      console.error('DEBUG click at', at, 'hit box', hb, 'hit now', await box(hit).catch(() => null), 'under pointer', under && `${under.localName}.${(under.attributes ?? []).join(' ')}`, 'note', await pillText());
      await shot('fail-open');
      throw e;
    });
  const openBox = await hostBox();
  assert.deepEqual(openBox, await hostBox());
  assert.equal(Math.round(openBox.x), Math.round(moved.x), 'opening does not move the window');
  step('clicking the signer opens the full window in place');
  await page.mouse.move(5, 5);        // no hover glow in the picture
  await page.waitForTimeout(400);     // let the panel finish fading in
  await shot('5-open');
  const settingsBtn = await find((tag, a) => tag === 'summary' && a['aria-label'] === 'Signing settings');
  await click(settingsBtn);
  await until(async () => visible(await byLabel('Size: large')), 'the settings menu');
  await click(await find((tag, a) => tag === 'input' && a['aria-label'] === 'Show the gloss under the signer'));   // turn on the gloss line
  await page.mouse.move(5, 5);
  await shot('5b-settings');
  await click(settingsBtn);
  step('settings menu opens (size, what is behind the signer, gloss line)');
  await click(await byLabel('Hide the window, show only the signer'));
  await until(async () => !(await visible(await byLabel('Turn ASL signing off'))), 'the window to close');
  step('"Hide" goes back to the signer only');

  // 7. A plan arrives and is signed.
  if (LIVE) {
    await until(async () => polls > PLAN_AT, 'the plan to be delivered', 40000);
    await page.waitForTimeout(1500);
    await shot('6-signing');
    step(`plan delivered after ${polls} polls`);
  } else {
    sendPlan = true;            // a finished sentence just ahead of the viewer: it is signed when the video gets there
    await until(async () => (await find((tag) => tag === 'dd', { all: true }).then(async ns => {
      for (const n of ns) if ((await textOf(n)) === fixture.plan.english) return true; return false; })), 'the prepared sentence to be signed at its time', 30000);
    step('a prepared sentence is signed when the video reaches it');
    await page.waitForTimeout(600);
    await shot('6-signing');
    finishPrep = true;
    await until(async () => (await asl.getAttribute('data-progress')) === null, 'the progress to finish', 15000);
    assert.equal(await pillText(), null, 'no note once the whole video is ready');
    step('when the whole video is ready the progress line and the note go away');
  }

  // 8. The spot is kept relative to the player: make the player smaller, the window follows.
  await page.$eval('#movie_player', n => { n.style.width = '800px'; n.style.height = '450px'; });
  await page.waitForTimeout(600);
  const small = await hostBox();
  const p2 = await page.$eval('#movie_player', n => { const r = n.getBoundingClientRect(); return { x: r.x, width: r.width }; });
  assert(Math.abs((small.x - p2.x) / p2.width - (moved.x - player.x) / player.width) < 0.02, 'same place relative to the player');
  assert(small.width < moved.width, 'smaller player, smaller window');
  step('window keeps its place and share of the player when the player shrinks');
  await shot('7-smaller-player');

  // 9. Turning it off from the player bar removes the window.
  await asl.click();
  await until(async () => !(await page.$('[data-slg-overlay]')), 'the window to go away');
  assert.equal(await asl.getAttribute('aria-pressed'), 'false');
  step('turning it off from the player bar removes the window');
  void host;
  assert.deepEqual([...new Set(deprecated)], [], 'Chrome reported deprecated features');
  step('no deprecated features reported');
  console.log('PASS: extension e2e on the stand-in YouTube page' + (CAPTIONS ? ' (captions)' : FALLBACK ? ' (fallback)' : WAKE ? ' (server switched on first)' : ''));
} catch (e) {
  if (e !== DONE) {
    console.error('FAIL:', e instanceof Error ? e.stack : e);
    process.exitCode = 1;
  }
} finally {
  await context.close();
}
