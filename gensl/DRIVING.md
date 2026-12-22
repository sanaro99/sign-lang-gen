# Driving the avatar from a program

Yes, a program can drive Bruce. The avatar page (`avatar.html`) has a small control interface. Any program
sends it a caption's worth of signing, and the avatar plays it:

```js
{ gloss: "ME NOT UNDERSTAND",            // the translator's gloss (a string or a list of words)
  text: "I don't understand.",           // the English caption (shown under the avatar)
  nmm: { yes_no_question: false, wh_question: false, conditional: false, negation: true },
  duration: 2.5 }                        // seconds the caption is on screen (optional)
```

`nmm` is exactly what our translator (`NMMClassifier` in sign-lang-gen) already returns, so its output
can be passed straight in.

## How it fits the YouTube pipeline

```
YouTube captions (with start/end times)
   → translator (gloss + the four face markers), done ahead of time or a little ahead of playback
   → Chrome extension content script, watching video.currentTime
   → when a caption's start time arrives: send it to the avatar
   → avatar.html in the picture-in-picture frame plays the signs, timed to fit the caption
```

Things to try now:

- `driver-example.html` plays `sample-captions.json` (5 captions in the translator's output format) against a
  pretend video clock. It works the same way a content script would.
- Its second box sends any gloss you type.

To run them, go to this folder, run `python3 -m http.server 8000`, then open
http://localhost:8000/driver-example.html.

## Two ways to talk to it

### 1. In the same page: `window.signAvatar`

```js
await new Promise(r => signAvatar.ready ? r() : addEventListener('gensl-ready', r, {once: true}));
const result = await signAvatar.play({ gloss: 'HELLO ME DEAF', nmm: {}, duration: 2.5 });
// result = { stopped: false, skipped: [], seconds: 2.5 }
```

| Call | What it does |
|---|---|
| `play(item)` | Signs one item. It returns a promise that resolves when the signing ends |
| `stop()` | Ends the current item now |
| `setFace(name, strength)` | Holds a face, e.g. `'Happy'` (see `faces()`) |
| `setMouth(name)` | Holds a mouth shape, e.g. `'MM'` (see `mouths()`) |
| `setHandshape(name)` | Shows one handshape (see `handshapes()`) |
| `setSpeed(x)` | Sets the overall speed. `0` pauses, which is useful when the video pauses |
| `signs()`, `faces()`, `mouths()`, `handshapes()` | List what the avatar knows |

### 2. In an iframe (the extension case): `postMessage`

Embed `avatar.html?embed=1` (the character only, filling the frame; add `&caption=0` to hide the gloss caption).
Add `&bg=none` to draw only the character, with everything around him see-through (the YouTube extension uses this).
Messages are plain objects with a `type`. Add an `id`, and the reply comes back with the same `id`.

| Send | Reply |
|---|---|
| `{type:'gensl.play', ...item}` | `{type:'gensl.done', stopped, skipped, seconds}` when the signing ends |
| `{type:'gensl.stop'}` | `{type:'gensl.ok'}` |
| `{type:'gensl.face', name, strength}` / `{type:'gensl.mouth', name}` | `{type:'gensl.ok'}` |
| `{type:'gensl.speed', value}` | `{type:'gensl.ok'}` |
| `{type:'gensl.view', yawDeg, pitchDeg, zoom}` | `{type:'gensl.view', yawDeg, pitchDeg, zoom}`: the viewer's angle on him, relative to the upper-body framing (yaw ±70°, + toward the viewer's right; pitch −15° to 35°, + from above; zoom 0.5 to 1.8, > 1 closer), as applied |
| `{type:'gensl.info'}` | `{type:'gensl.info', ready, signs, faces, mouths}` |
| (when loaded, sent by the avatar) | `{type:'gensl.ready', signs, faces, mouths}` |
| (as he moves, sent by the avatar) | `{type:'gensl.bounds', x, y, w, h}`: a box around his head, arms and hands, as fractions of the frame, sent when it changes |

The avatar only listens to the page that embeds it.

## Item fields

| Field | Meaning |
|---|---|
| `gloss` | The words to sign, as `"A B C"` or `["A","B","C"]` |
| `text` | The English caption shown under the avatar (optional) |
| `nmm` | The four face markers. A question and negation together keep the question eyebrows and add the head shake |
| `face` | A face name, which overrides `nmm` (e.g. `'Happy'`). Optional |
| `mouth` | An ASL mouth shape held for the item (e.g. `'MM'`, `'CHA'`). Optional. Later the translator can tag these |
| `mouthing` | `false` turns off the light English mouthing |
| `duration` | Fits the signing into this many seconds. Speed stays within 0.7× to 2× so it never looks frantic |
| `rest` | `false` keeps the hands up at the end, for captions that follow each other closely; if nothing follows within 1.5 s they go back to rest |
| `queue` | `true` waits for the current item to finish. Without it, a new item interrupts the current one |

## A content-script sketch for YouTube

```js
// Runs on youtube.com/watch. `captions` = translator output: [{start, end, text, gloss, nmm}, ...]
const video = document.querySelector('video');
const frame = document.createElement('iframe');
frame.src = chrome.runtime.getURL('avatar/avatar.html?embed=1');
frame.style.cssText = 'position:fixed;right:16px;bottom:80px;width:320px;height:400px;border:0;z-index:9999';
document.body.append(frame);

let ready = false, next = 0;
addEventListener('message', e => { if (e.source === frame.contentWindow && e.data?.type === 'gensl.ready') ready = true; });
const send = m => frame.contentWindow.postMessage(m, '*');

function onTime(){
  if (!ready) return;
  const t = video.currentTime;
  while (next < captions.length && captions[next].end < t) next++;           // skip what's already over
  if (next < captions.length && captions[next].start <= t) {
    const c = captions[next++];
    send({type: 'gensl.play', gloss: c.gloss, text: c.text, nmm: c.nmm,
          duration: c.end - t, queue: true, rest: !(captions[next] && captions[next].start - c.end < 0.8)});
  }
}
(function loop(){ onTime(); video.requestVideoFrameCallback ? video.requestVideoFrameCallback(loop) : requestAnimationFrame(loop); })();
video.addEventListener('pause',  () => send({type: 'gensl.speed', value: 0}));
video.addEventListener('play',   () => send({type: 'gensl.speed', value: 1}));
video.addEventListener('seeked', () => { send({type: 'gensl.stop'}); next = captions.findIndex(c => c.end > video.currentTime); if (next < 0) next = captions.length; });
```

Notes for the extension:

- Ship `avatar.html`, `bruce.glb` and `textures/` inside the extension, and list them in
  `web_accessible_resources` so the YouTube page can load the frame.
- The avatar page loads Three.js from a CDN today. A Chrome extension can't load remote code (Manifest V3),
  so bundle three.js with the extension.
- If the avatar falls behind (long captions, slow computer), send the next item without `queue` so it jumps
  ahead and stays in step with the video.

## Recorded motion: `slg-motion/1`

The pipeline service in this repository (`pipeline/service/voice/motion.py`, see `pipeline/README.md`) sends one self-contained
handoff per sentence with recorded motion (Studio Galt mocap, CC0; 3D-LEX mocap, CC BY 4.0; motion estimated from WLASL videos,
non-commercial) embedded. Play it with:

- same page: `await signAvatar.playMotion(handoff, {rate})` (set `handoff.rest = false` to hold the last pose for up to 1.5 s, until the next sentence);
- iframe: `{type: 'gensl.motion', id, handoff, rest, rate}`; the reply is `gensl.done` with a report.

`rate` (optional, 0.5 to 1.5, default 1) plays that one sentence faster or slower, for example to keep step with a
video when signing runs longer than the speech. It is separate from `gensl.speed`, which pauses and resumes.

The handoff carries, per sign, `startMs`, `durationMs`, `holdMs`, `size`, `tension`, `space` (metres:
forward, down, side), `aimYawDeg` (+ = signer's left) and the motion source: `clip` (a key into `clips`),
`fingerspell` (`letters`, clip keys), `procedural` (one of the 8 hand-made signs) or `missing` (the previous
pose is held and the gloss is reported in `skipped`). `face` is a 50 ms track of ARKit weights plus
`headYawDeg`, `headPitchDeg` and `bodyYawDeg`, played as given. `gensl.ready` lists `motion: ['slg-motion/1']`.

The report has each sign's planned and actual start time (`signs`), sampled face weights (`face`), and the
largest joint step per 60 fps frame by phase (`continuity`: lead, sign, join, rest). `signAvatar.checkMotion(h)`
samples a handoff offline at 60 fps without playing it. `avatar.html?motion=file.json` plays saved handoffs.

While it plays, arms and hands are kept from passing through the body, the face and each other
(`pipeline/NATURAL-MOTION.md`, "Hands and arms stay outside the body"). `?nocontact` switches that off to compare, and
`signAvatar.checkContact(h)` reports every overlap in a handoff before and after it, in metres, without playing it.
`?noskin` shows the arms and hands with the file's own skin weights, and `?noelbow` leaves the elbows where they were recorded.

## What it can't do yet

- **Hand-made items know only 8 signs**: HELLO, ME, YOU, DEAF, NOT, UNDERSTAND, THANK-YOU, I-LOVE-YOU. Recorded
  motion (above) covers about 3,500 glosses: Studio Galt (mostly A–D, one hearing signer), about 570 everyday
  signs from 3D-LEX (native signers, rougher finger data) and about 1,000 more from WLASL videos (rougher still,
  and non-commercial). None is reviewed by Deaf signers yet. `pipeline/README.md` explains how sources are added.
- The hand-made signs are rough approximations, right hand only.
- Recorded clips have no face data; the face comes from the planner's tracks.
- Arms and hands are kept out of the body and out of each other for recorded motion (`playMotion`), not for the
  hand-made items (`play`).
