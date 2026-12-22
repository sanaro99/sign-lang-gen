# Speech-to-sign pipeline

This folder turns the speech in a YouTube video into signing by Bruce, the avatar in this repository. It runs
on your own computer at no cost. Experimental machine signing, pending Deaf ASL review.

```
video audio (browser extension)
  -> speech to text (Parakeet), speaker and voice analysis
  -> English to ASL gloss (sign_language_gen prompt, any model on an OpenAI-style server; Ollama by default)
  -> gloss check: sanity check, SignIR meaning check, at most one retry
  -> signing plan: timing, holds, size, question and negation faces from the gloss and the voice
  -> slg-motion/1 handoff: recorded motion per sign, fingerspelling for words with no sign
  -> Bruce plays it (avatar.html, signAvatar.playMotion)
```

Most of this code comes from the kirosign project (MIT-0). See "Where it came from" below.

## Folders

- `service/` is the local service (Python, FastAPI) on http://127.0.0.1:8788 (kirosign uses 8787, so both can run).
- `extension/` is the Chromium extension (TypeScript). It captures the video's audio after you allow it, and
  shows Bruce over the player.
- `config.example.json` lists the settings. Copy it to `config.json`, which git ignores.
- `motion-assets/` holds the motion library. It is local only and git ignores it.

## Set up

1. **Settings.** Copy `config.example.json` to `config.json`. `glossRepo` already points at this
   repository (the translator lives in `src/aslgloss/`); point `signirRepo` at SignIR (leave it empty to skip the check). Set `llm.model` to any model your
   server has. Each setting can also be an environment variable; `service/config.py` lists them.
2. **Python.** In `service/`, create a virtual environment and run `pip install -r requirements.txt`. Then run
   `python tools/fetch_models.py` once to download the speech and speaker models.
3. **Motion library.** Bruce's signs come from several sources, each read by its own adapter in
   `service/signsources/` and built into one library by `python tools/build_sign_library.py`. Every source
   turns its signs into the same skeleton format; the shared steps after that (conversion, trimming, finger
   repair, mirroring to the right hand, quality checks) are the same for all. When two sources have a sign, the
   one listed first plays (default order: written descriptions, Studio Galt, 3D-LEX, Studio Galt raw takes, WLASL; change it with `--order`).
   `--list` shows which sources are on this machine, `--only <id>` rebuilds one source and keeps the rest.
   Or point `motionLibrary` at a library that is already built. Source data goes in `motion-assets/`:

   | Source | Kind | Put this in `motion-assets/` | Licence |
   |---|---|---|---|
   | `studio-galt` | motion capture | `studio-galt/SLMA-2026-12-01-json.zip` (the archive's JSON pack) | CC0 |
   | `3d-lex` | motion capture | `3d-lex/ASL_ANIM_GLB.zip` (OSF, https://doi.org/10.17605/OSF.IO/G7U9C: ASL, Animation Data) | CC BY 4.0, credit required |
   | `studio-galt-raw` | motion capture (uncleaned) | `studio-galt-raw/json/*.json`, made by `python tools/fetch_studio_galt_raw.py` (downloads only the wanted takes); optional `studio-galt-raw/picks.json` | CC0 |
   | `wlasl` | video | `wlasl/words/W001_ALMOST.mp4 ...` plus `word_manifest.json` (the asl-gen project's word videos) | research and non-commercial only |
   | `described` | built from words plus a recording | nothing: it uses `service/signsources/descriptions.yaml` and the clips above | that of the recording it uses |

   **Correcting a sign, or adding one, in words.** When a video sign comes out wrong, describe it in
   `service/signsources/descriptions.yaml`: handshape, which way the fingers point and the palm faces, where the hand
   is, what touches what. The file's first lines list the words it understands; any other word is an error that says
   what to use. Then run `python tools/build_sign_library.py --only described` (seconds) and restart the service. The
   movement and timing still come from the recording; a sign with no recording can be made from words alone (`takes`,
   `moves`). `python tools/check_sign_descriptions.py --asl-lex <signdata.csv>` compares the descriptions with
   ASL-LEX 2.0. How it works and what it cannot do: `NATURAL-MOTION.md`, "Signs from written descriptions".

   Video sources need `pip install mediapipe opencv-python` and the MediaPipe Holistic model at
   `motion-assets/models/holistic_landmarker.task` (from
   https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task).
   Reading the videos takes about 3 seconds each per core; the results are cached in `wlasl/landmarks/`, so
   later rebuilds take minutes. To add a new source, write one adapter (a `SignSource` subclass that yields
   each sign as a Mixamo pose JSON, see `signsources/base.py`), register it in `signsources/__init__.py`, and
   note its licence in the table above. A new set of sign videos only needs a `VideoSource` subclass that lists
   the files and their glosses (see `signsources/wlasl.py`).
   Studio Galt signs uploaded after the pack (or missing from it) can be added from each sign's own
   `FBX Files/Mixamo/... Mixamo TPose.fbx` in the archive: convert each with
   `node tools/fbx_to_pose_json.mjs <in.fbx> "motion-assets/studio-galt/extra/<ASL X>/<id>.json"` (needs
   `npm install` in `extension/`), then build with `--studio-galt-extra ../motion-assets/studio-galt/extra`.
   The converter matches the pack's own version of a sign to within 0.1 degrees. Their Manny/UE mannequin
   files are a different retarget and do not match, so they are not used. (`build_motion_library.py` and
   `import_3dlex.py` still work but only cover their one source.)
4. **Translator options.** `gloss` in `config.json` turns on sign_language_gen's additions: `signLibrary` (hints of signs Bruce can play, and swaps of unplayable words; build `data/sign_library/synonyms.json` with its `scripts/build_sign_synonyms.py` for synonym hints), `discourseMemory` (names, their points in space and the topic carried from sentence to sentence) and `retrieval.k` (that many ASLLRP examples per sentence; needs `pip install faiss-cpu sentence-transformers`). All are off by default. `/v1/info` shows which are on, and each plan's `translation` field shows what they did.
   Two more options make the translation itself better (`service/voice/plain.py`, `service/voice/choose.py`):
   `plainRules` spells out contractions before translating ("don't" becomes "do not", so the negation is its own
   word), and `choose` makes a few more glosses when the first one shows a problem (a SignIR meaning alarm, a
   failed sanity check, or two or more words Bruce cannot sign) and signs the best one. The extra glosses are the
   gloss of a plain-English rewrite (long or tricky sentences only, and only when the rewrite keeps every
   number, name, negation and question), the translator asked again with the problem named, and the same prompt
   with some randomness. Each extra gloss is one more model call, so `choose.candidates` caps them. When `choose`
   is on it replaces the gloss check's one retry. Both are on by default (`plainRules`, and `choose` in
   "problems" mode with up to 3 glosses: a NOT removed when SignIR says it was added, the "fix" ask, then a
   sample), because they measured better on gemma4:e4b (`eval/README.md`); the plain-English rewrite is there
   to try (`choose.order`), but did not beat the others. Set `choose.mode` to "off" for the old single gloss with one retry. `tools/eval_translation.py` measures these settings on your own
   model (see "Measuring translation" below).
5. **Model.** Start Ollama with your model, for example `ollama pull gemma4:e4b`. A vLLM or llama.cpp server
   works too: set `llm.baseUrl`.
   **Windows laptop, one command:** `local/README.md` runs a small Gemma 4 model in Unsloth Studio on the
   built-in GPU (about 1 second a sentence) and starts the service with `local/start-local.ps1`.
   **Hosted on Amazon Bedrock (no local model):** Bedrock's OpenAI-style endpoint takes the same requests, so
   only settings change. Create a Bedrock API key in the AWS console (Bedrock, API keys) and set
   `SLG_LLM_BASE_URL=https://bedrock-mantle.us-west-2.api.aws/v1`, `SLG_LLM_API_KEY=<the key>` and
   `SLG_MODEL=<model id>` (list the ids with `GET /v1/models` and the key as a bearer token). Keep the key in an
   environment variable, never in `config.json` or git. If the model rejects `reasoning_effort`, set
   `llm.reasoningEffort` to "". Bedrock bills per token: our gloss prompt is about 1,000 input tokens per call.
   To run the whole service on AWS for testers (one small server that switches itself off when idle), see
   `deploy/aws/README.md`.
6. **Extension.** In `extension/`, run `npm ci`, then `npm run build`. Load `extension/dist/demo` in Chrome
   (open chrome://extensions, turn on Developer mode, choose Load unpacked). Its ID is
   `cpcohlbhfkfccielappglkngmmlojjnh`, which matches `extensionOrigin` in the example settings. Turn off the
   kirosign extension while you use this one, because both put an overlay on YouTube. Instead of building it,
   you can download it from the repository's Actions page (each "GenSL" run keeps a `gensl-extension-<version>` download, one zip that unzips straight to the folder to load) or from a
   `gensl-extension-v*` release, unzip it and load that folder.

## Run

From `service/`, run `python app.py`. Open a YouTube video, click the **ASL** button in the player bar (next to CC),
allow audio, and play. How the signing window works is in `extension/README.md`.
### Captions plus the live voice (first choice)

When the video has captions (its own, or YouTube's automatic ones), the extension reads the caption track that
YouTube's player loads in your browser and sends it to the service when you turn signing on. The service then
translates every sentence into gloss ahead of time, starting where you are watching, even while the video is paused.
The video's audio is still listened to as it plays, but only for what needs the voice: when the speaker finishes a
sentence, its ready gloss is shaped by how it was said (pace, stress, pauses, a rising question) and Bruce signs it
well under a second later (0.5 to 0.7 s on the AWS test server, against about 2.5 s when the sentence is also recognised and translated live). No speech recognition or translation has to run live, so a small server keeps up.

- If captions are off, the extension turns them on in the player so that they load (you will see them on screen).
- **Progress** shows under the ASL button and in the note under Bruce ("Listening · 40% translated from captions").
- If the video has no captions, or they cannot be read, the extension goes on to whole-video preparation below, or
  to live listening.
- Turn it off with `"captionPrepare": false` in `config.json`.

> **Demo only.** The extension reads captions from inside YouTube's own page, not through YouTube's published API.
> Like the download below, this is for the demo and research prototype only.

### Whole-video preparation

When there are no captions to use, the service downloads the video's whole audio from YouTube (with `yt-dlp`, installed by
`requirements.txt`; keep it current with `pip install -U yt-dlp`, since YouTube changes often). It then finds every
sentence and translates them one by one in the background, starting with the part you are watching and moving
forward, even while the video is paused. The downloaded file is deleted as soon as it is read.

- **Nothing ever blocks playback.** You can play at any time; Bruce signs every sentence that is ready when the video
  reaches it. If you want signing all the way through, pause for a while and let it catch up.
- **Progress** shows as a blue line under the ASL button and as a note under Bruce ("Ready up to 4:10 · 35% prepared").
  When you jump ahead, preparation moves to the new spot.
- **Ready sentences are kept** like rehearsals, so watching the video again (or another tab with the same video) starts
  fully prepared.
- **If the download fails** (live streams, videos over 3 hours, a blocked download, or `yt-dlp` not installed), the
  note says why and the extension falls back to listening to the audio as it plays, a few seconds behind.
- Turn it off with `"prepare": false` in `config.json`; the extension then always listens live.

> **Demo only.** Downloading YouTube audio is outside YouTube's terms of service. It is here for the demo and research
> prototype only. Before real or commercial users, get YouTube's permission or replace it (for example with live
> listening only, or captions through an approved route).

### Live listening

Without preparation, Bruce signs each sentence as soon as its plan is ready; nothing waits on purpose. The wait you see is the time
to hear the end of the sentence (a 500 ms pause) plus speech recognition, translation and the check. Translation
is the slow part: about 6 seconds a sentence with gemma4:e4b on a laptop CPU, much less on a GPU.

To test without a browser, run `python tools/live_replay.py --wav some-video.mp4 --seconds 90`. It replays a
file through the whole pipeline and prints timings.

**Demo page (live or replay).** Copy `tools/demo.html` to `motion-assets/demo/index.html` and put a clip next to it
as `clip.wav`. Serve the repository root (`python -m http.server 8000`), add `"pageOrigins": ["http://127.0.0.1:8000"]`
to `config.json`, start the service, and open http://127.0.0.1:8000/gensl/pipeline/motion-assets/demo/.
- **Live** streams the clip's audio to the service as it plays, exactly as the extension does: speech to text, gloss,
  check and plan all run then, and Bruce signs each sentence the moment its plan arrives. Each sentence shows how long
  after the speaker finished it was ready, so the lag is visible. Any local audio or video file can be picked instead.
- **Replay saved run** plays `plans.json` from `live_replay.py --save-plans`, each sentence when the speaker starts it,
  since its plans are already made.

`pageOrigins` accepts only `http://127.0.0.1:<port>` and `http://localhost:<port>`; it is empty by default, so only the
extension can call the service.

## Measuring translation

`tools/eval_translation.py generate` runs a list of sentences through the real translator, SignIR and sign library,
making every candidate the pick could use and timing each one; `report` then replays each setting offline and
prints time per sentence, how many glosses changed, SignIR alarms, words Bruce cannot sign and, where a reference
gloss exists, chrF and BLEU. `eval/captions-dev.jsonl` has 48 caption-style sentences written for this. Keep runs
on restricted data (ASLLRP) in a gitignored folder such as `motion-assets/`. If huggingface.co is unreachable
and the embedding model is already cached, set `HF_HUB_OFFLINE=1`.

```
python tools/eval_translation.py generate --input ../eval/captions-dev.jsonl --out ../motion-assets/eval/run-01
python tools/eval_translation.py report --run ../motion-assets/eval/run-01 --dump
```

## Checks

- Service: `python -m pytest tests -q` (in `service/`)
- Extension: `npm run check` (in `extension/`), then `npm run e2e`, which loads the built extension into Chromium on
  a stand-in YouTube page with a stand-in service (add `--shots <folder>` for screenshots).
- GitHub runs all of these on every change to `gensl/` (`.github/workflows/gensl.yml`) and keeps the packaged
  extension zip. Pushing a tag like `gensl-extension-v0.2.0` also publishes it as a release.

## What changed from kirosign

- **The model is a setting.** It is reached through an OpenAI-style client, not pinned to one Gemma version.
  Thinking models are asked not to think (`llm.reasoningEffort`), or they return no gloss.
- **Each gloss is checked before Bruce signs it.** First comes a sanity check, then SignIR's meaning check.
  On a high-confidence alarm, the translator gets one retry. The retry is kept only if it fixes something
  and makes nothing worse. Every plan carries the verdict: `match`, `unknown`, `alarm` or `unchecked`.
  "Unknown" is never shown as verified.
- **The meaning check is SignIR's scored one** when its model folder (`private/scorer`) is in the SignIR checkout and
  SignIR is installed with its `scorer` extra. The folder is private and is copied by hand. Without it the check
  uses SignIR's rules alone, and `signir.scorer` in the service info is `null`.
- **Words with no recorded sign are fingerspelled** instead of left blank. Each one is marked as
  fingerspelled. Before that, English forms play their base sign (QUICKLY plays QUICK, plurals and
  -ING/-ED forms their root) and words ASL signs with another word's sign play that sign (BEAUTIFUL plays PRETTY,
  PROBABLY plays MAYBE, DO plays DID, which is the same sign). Both are marked as approximations in the handoff.
  The lists are in `service/voice/wordforms.py`; keep `SAME_SIGN` to clear one-sign pairs.
- **Pointing glosses with extra marks** (`IX-2P-PL`, `IX-LOC-A`) are pointed, not spelled. Numbers use the
  number clips; a number with no clip of its own (60, SIXTY, 2000) is signed digit by digit in one place.
- **Not spelled needlessly (2026-12-21).** IT, HE and HIM point to the side; US plays WE and ITS plays HIS.
  Capitalised words that are not names (Earth, Monday, Christmas, English, Deaf, ...) are signed when there
  is a sign; other capitalised words are still spelled as names. A word and a number run together by the
  recogniser (NOVEMBER2000) are split, and a hyphenated compound with no sign whose parts have signs (FOR-FUN)
  plays its parts. On the first minute of a NASA video Bruce spent 40 of 109 seconds of signing spelling words;
  capitalised words with a sign were about 7 of those seconds. The translator's ASLLRP marks are read, not
  spelled: `ns-fs-MARY` is spelled MARY, `ns-CHICAGO` plays the CHICAGO sign, STUDENT-PL plays STUDENT,
  HAVENEG plays HAVE NOT, and OF is dropped. All-capitals words (TV) are signed when there is a sign.
- **Third-person points with extra marks aim to the side**, not at the viewer.
- **A retry that adds stray points or grows much longer is thrown away**, even when SignIR prefers it.
- **Left behind:** the recorded-video (WLASL) path, because those clips are non-commercial, along with the
  fixed caption list and kirosign's extension key.

## Known limits

- **About 4,200 signs, from four sources (2026-12-12).** Studio Galt (motion capture) covers mostly words
  starting A to E: 2,137 of their signs. Their uncleaned raw takes (same signer, same suit and gloves, CC0) cover
  the rest of the alphabet; about 1,560 words play from them, including 885 that used to play from WLASL video
  and DEAF, LOOK, FINE, KIND, THANK. 3D-LEX (motion capture) adds about 570 everyday signs. WLASL video now
  fills only the few words no better source has (67 of them), after written descriptions and same-sign
  studio takes (see below).
- **950 of the 1,000 most common English words play a sign (2026-12-21; 863 before).** ASL has no sign of its own for
  39 more (the, of, is, names, and U.S., which is spelled U-S). Eleven are spelled because no reliable source was found: least, along, matter, data,
  among, media, security, damn, district and two swear words. Of the 3,000 most common words, 2,646 play a sign. The gain comes
  mostly from sending a word to the same sign under another word (WENT to GO, CHINESE to CHINA, CHOOSE to PICK;
  `voice/wordforms.py`). "Plays a sign" does not mean "right in every sentence": BILL always plays the bill to pay.
  Count again with `python tools/word_coverage.py --list`.
- **Raw takes are uncleaned (see `RAW-MOCAP.md`).** Glove tremor is smoothed lightly and sagging arms are lifted
  a little, and each take is turned to face front, but a take can still be a false start or a less common form,
  hands can sit low (TIME), and about 4% of takes are signed with the left hand (as in the cleaned archive, they
  are kept as recorded). Nobody has
  checked them against the meaning yet: Deaf review is the next step.
- **Video signs are stand-ins.** They come from one ordinary video per word, so finger shapes are rougher than
  mocap, depth is estimated, and a few hands land too far to the side. Body and head do not move. They
  play only when no motion-capture source has the word, and the index marks each clip with its source. WLASL
  is for research and non-commercial use only: swap these clips for a commercial-use source before selling.
- **3D-LEX hands are rougher than Studio Galt's.** The fingers are sometimes more spread than they should be,
  and a few takes put the hand in an odd place (YES is held far to the side). Studio Galt plays when both
  have a sign. 3D-LEX mixes left- and right-handed takes, so the left-handed ones are mirrored to the right
  hand.
- **Fingerspelling and finger noise (improved 2026-12-11, see `NATURAL-MOTION.md`).** Bruce now spells each word
  in one place (the arm no longer swings from letter to letter, because each letter was recorded at its own arm
  position), holds the last letter a little longer, and plays video-made signs through a clean-up that removes
  finger and wrist glitches. Mocap clips get only a light 5-frame smoothing of the fingers, so real wiggles
  (APPLAUSE) stay. Still true: letters whose palm faces a different way (H, G) turn the wrist fast, as a signer's
  does, and glove noise slower than a few frames is kept.
- **SignIR's limits.** It cannot see a dropped negation without face markers. "I don't like coffee" glossed
  without NOT still passes. It also reads a number after its noun (DOG 3), which is normal in ASL, as a wrong
  count. That raises a false alarm and a retry.

## Where it came from

kirosign (`kiro-express`, MIT No Attribution, Copyright 2025 Amazon.com, Inc. or its affiliates). The files
were copied from its `generation-service/` and `extension/` and adapted as described above.
`service/tools/signir_worker.py` imports SignIR and is therefore GPL-3.0-only. It runs as a separate process.

## Motion data credits

The avatar as it runs now uses some sources that are for **research and non-commercial use only** (marked below). It is a
proof of concept; replace them before any commercial use.

- Studio Galt Sign Language Mocap Archive, CC0 1.0. https://github.com/StudioGalt/Sign-Language-Mocap-Archive
- Studio Galt Sign Language Mocap Archive, Raw Mocap folder (uncleaned takes), CC0 1.0. Changes made here:
  converted to this library's format, end snaps trimmed, finger glitches repaired, light hand smoothing, and a
  turned to face front, and a fixed arm lift for hands below the chest (`RAW-MOCAP.md`).
- 3D-LEX v1.0 (ASL), CC BY 4.0. O. Ranum, G. Otterspeer, J. I. Andersen, R. G. Belleman, F. Roelofsen,
  "3D-LEX v1.0: 3D Lexicons for American Sign Language and Sign Language of the Netherlands", LREC-COLING 2024
  Sign Language Workshop. https://doi.org/10.17605/OSF.IO/G7U9C. Changes made here: converted to this
  library's format, left-handed takes mirrored, end-of-take snaps trimmed, short finger glitches smoothed,
  takes with remaining finger glitches left out. Anyone showing these signs must keep this credit.
- WLASL, research and non-commercial use only. D. Li, C. Rodriguez Opazo, X. Yu, H. Li, "Word-level Deep Sign
  Language Recognition from Video: A New Large-scale Dataset and Methods Comparison", WACV 2020.
  https://dxli94.github.io/WLASL/. Motion estimated from the videos with MediaPipe Holistic (Apache 2.0).
  Most written descriptions take their timing and path from these videos too.
  Not for commercial use; replace before any paid release.
- ASL-LEX 2.0, **CC BY-NC 4.0 (non-commercial)**. Z. S. Sehyr, N. Caselli, A. M. Cohen-Goldberg, K. Emmorey, "The ASL-LEX
  2.0 Project", Journal of Deaf Studies and Deaf Education 26(2), 2021. https://osf.io/zpha4/. Used to check 20 of the 33
  written descriptions (handshape, number of hands, contact; the other 13 signs have no matching entry) and to find words that share a sign. Its data is not in this repository.
- ASLLRP Sign Bank (Rutgers and Boston University), research use, no redistribution. https://dai.cs.rutgers.edu/dai/s/signbank.
  Used only to look up which English words share a sign. Its data is not in this repository.
- Written sign guides, for signs without a recording (named at each sign in `service/signsources/descriptions.yaml`, and
  described in our own words): Lifeprint, https://www.lifeprint.com (SEASON; also that DIRT and GROUND share a sign), and
  Baby Sign Language, https://babysignlanguage.com (SEASON, OIL).
- wordfreq (R. Speer), for the list of common words the coverage is counted on. https://github.com/rspeer/wordfreq.
