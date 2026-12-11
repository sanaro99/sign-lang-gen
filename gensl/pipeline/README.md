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

1. **Settings.** Copy `config.example.json` to `config.json`. Point `glossRepo` at your sign_language_gen
   checkout and `signirRepo` at SignIR (leave it empty to skip the check). Set `llm.model` to any model your
   server has. Each setting can also be an environment variable; `service/config.py` lists them.
2. **Python.** In `service/`, create a virtual environment and run `pip install -r requirements.txt`. Then run
   `python tools/fetch_models.py` once to download the speech and speaker models.
3. **Motion library.** Download the Studio Galt Sign Language Mocap Archive JSON pack (CC0) into
   `motion-assets/studio-galt/`. Then run `python tools/build_motion_library.py`. Or point `motionLibrary` at
   a library that is already built.
   Signs uploaded after the pack (or missing from it) can be added from each sign's own
   `FBX Files/Mixamo/... Mixamo TPose.fbx` in the archive: convert each with
   `node tools/fbx_to_pose_json.mjs <in.fbx> "motion-assets/studio-galt/extra/<ASL X>/<id>.json"` (needs
   `npm install` in `extension/`), then build with `--extra ../motion-assets/studio-galt/extra`. The converter
   matches the pack's own version of a sign to within 0.1 degrees. Their Manny/UE mannequin files are a
   different retarget and do not match, so they are not used.
   To add the 3D-LEX signs (about 700 everyday ASL signs, CC BY 4.0, see below), download `ASL_ANIM_GLB.zip`
   from its OSF page (https://doi.org/10.17605/OSF.IO/G7U9C: 3D-LEX v1.0 data, ASL, Animation Data) into
   `motion-assets/3d-lex/`, then run `python tools/import_3dlex.py`. It adds the clips to the built library
   and keeps the Studio Galt ones. Run it again after every `build_motion_library.py`, which rewrites the index.
4. **Model.** Start Ollama with your model, for example `ollama pull gemma4:e4b`. A vLLM or llama.cpp server
   works too: set `llm.baseUrl`.
5. **Extension.** In `extension/`, run `npm ci`, then `npm run build`. Load `extension/dist/demo` in Chrome
   (open chrome://extensions, turn on Developer mode, choose Load unpacked). Its ID is
   `cpcohlbhfkfccielappglkngmmlojjnh`, which matches `extensionOrigin` in the example settings. Turn off the
   kirosign extension while you use this one, because both put an overlay on YouTube.

## Run

From `service/`, run `python app.py`. Open a YouTube video, choose **Enable signing**, allow audio, and play.
Bruce signs each sentence about 2 seconds after the speaker finishes.

To test without a browser, run `python tools/live_replay.py --wav some-video.mp4 --seconds 90`. It replays a
file through the whole pipeline and prints timings.

## Checks

- Service: `python -m pytest tests -q` (in `service/`)
- Extension: `npm run check` (in `extension/`)

## What changed from kirosign

- **The model is a setting.** It is reached through an OpenAI-style client, not pinned to one Gemma version.
  Thinking models are asked not to think (`llm.reasoningEffort`), or they return no gloss.
- **Each gloss is checked before Bruce signs it.** First comes a sanity check, then SignIR's meaning check.
  On a high-confidence alarm, the translator gets one retry. The retry is kept only if it fixes something
  and makes nothing worse. Every plan carries the verdict: `match`, `unknown`, `alarm` or `unchecked`.
  "Unknown" is never shown as verified.
- **Words with no recorded sign are fingerspelled** instead of left blank. Each one is marked as
  fingerspelled.
- **Pointing glosses with extra marks** (`IX-2P-PL`, `IX-LOC-A`) are pointed, not spelled. Numbers use the
  number clips.
- **Third-person points with extra marks aim to the side**, not at the viewer.
- **A retry that adds stray points or grows much longer is thrown away**, even when SignIR prefers it.
- **Left behind:** the recorded-video (WLASL) path, because those clips are non-commercial, along with the
  fixed caption list and kirosign's extension key.

## Known limits

- **About 2,700 signs, still with gaps.** Studio Galt records alphabetically and is still uploading, so it covers
  mostly words starting A to D: 2,137 of their 2,175 distinct signs (as of 2026-12-10); the other 38 exist only
  as Manny/Rigify files or broken Mixamo exports. 3D-LEX adds about 570 everyday signs across the alphabet
  (for example GO, KNOW, SCHOOL, WANT, WATER, WORK). Of the 500 most common English words, 159 now have a
  recorded sign, up from 58. Many very common signs are still missing, including NAME, LIKE, ME, ONE, YEAR and
  FIND: their 3D-LEX files have no motion in them.
- **3D-LEX hands are rougher than Studio Galt's.** The fingers are sometimes more spread than they should be,
  and a few takes put the hand in an odd place (YES is held far to the side). Studio Galt plays when both
  have a sign. 3D-LEX mixes left- and right-handed takes, so the left-handed ones are mirrored to the right
  hand.
- **Fast letter changes.** When Bruce fingerspells, the wrist can turn up to about 55 degrees in a single
  frame between letters. The fix belongs in `avatar.html`, in the joins between letters.
- **Finger flicker in some recordings.** About 190 clips have finger joints that flick back and forth from
  frame to frame (for example ASSIGN, ANOTHER and AUTO MECHANIC). Some of this is glove noise. Some is real
  wiggling (APPLAUSE). A filter was tried and removed, because it cannot tell the two apart; these need a
  look on Bruce.
- **SignIR's limits.** It cannot see a dropped negation without face markers. "I don't like coffee" glossed
  without NOT still passes. It also reads a number after its noun (DOG 3), which is normal in ASL, as a wrong
  count. That raises a false alarm and a retry.

## Where it came from

kirosign (`kiro-express`, MIT No Attribution, Copyright 2025 Amazon.com, Inc. or its affiliates). The files
were copied from its `generation-service/` and `extension/` and adapted as described above.
`service/tools/signir_worker.py` imports SignIR and is therefore GPL-3.0-only. It runs as a separate process.

## Motion data credits

- Studio Galt Sign Language Mocap Archive, CC0 1.0. https://github.com/StudioGalt/Sign-Language-Mocap-Archive
- 3D-LEX v1.0 (ASL), CC BY 4.0. O. Ranum, G. Otterspeer, J. I. Andersen, R. G. Belleman, F. Roelofsen,
  "3D-LEX v1.0: 3D Lexicons for American Sign Language and Sign Language of the Netherlands", LREC-COLING 2024
  Sign Language Workshop. https://doi.org/10.17605/OSF.IO/G7U9C. Changes made here: converted to this
  library's format, left-handed takes mirrored, end-of-take snaps trimmed, short finger glitches smoothed,
  takes with remaining finger glitches left out. Anyone showing these signs must keep this credit.
