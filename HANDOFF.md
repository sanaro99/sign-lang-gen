# GenSL: where things stand (team catch-up, December 2026)

A short brief for teammates joining or returning to the work. Plain words first, details and links after.
Last updated 2026-12-15.

## What GenSL is

GenSL is a free Chrome extension that listens to the speech in a YouTube video and shows a 3D avatar (Bruce)
signing it in ASL in a small window over the video. Captions still leave a language gap for people whose first
language is ASL; GenSL tries to close it.

It grew out of three pieces of work:

1. **GenASL (early 2026):** a course prototype that turned captions into gloss with an LLM and stitched sign clips
   together. It worked as a demo, but chaining single signs misses ASL grammar.
2. **Summer 2026 independent study (this repo, `src/aslgloss/`):** English to ASL gloss, reproducing stage 1 of
   Zhang et al. (CHI 2025). Main finding: picking similar worked examples for each sentence (retrieval) beats a
   fixed example set. Adding neighbouring sentences did not help.
3. **Autumn 2026 independent study (`sanaro99/signir`):** SignIR Check. It reads the English and the gloss
   separately and checks that the gloss kept who did what, "not", and numbers. It shows the words behind every
   answer and says "unknown" rather than guess.

GenSL joins them: **speech, then English sentences, then gloss, then the SignIR check, then a signing plan, then Bruce.**

Honest status: it is a working prototype. **No Deaf signer has reviewed the signing yet.** Gloss is a lossy
scaffold, not ASL itself, and a SignIR "match" means only that the checked facts agree, not that the signing is
good ASL.

## How it works today

| Step | What happens | Where the code is |
|---|---|---|
| 1. Listen | The extension captures the video's sound (after the user allows it) and shows Bruce. An **ASL** button sits next to CC in YouTube's player bar. | `gensl/pipeline/extension/` |
| 2. Hear | Speech to text with word times (NVIDIA Parakeet, on the CPU), split into sentences at pauses, speaker matching, voice tone (loudness, pitch, speed, question rise). By default the service downloads the whole video's audio and prepares sentences in the background, starting where you are watching. Playback is never blocked. | `gensl/pipeline/service/` |
| 3. Translate | English to gloss with any model on an OpenAI-style server (local by default). Contractions are spelled out first ("don't" becomes "do not"). If a gloss looks wrong, up to 3 candidates are made and the best one is kept. Optional extras: hints of signs Bruce can play, memory of people and places, retrieved examples. | `src/aslgloss/` + `gensl/pipeline/service/voice/` |
| 4. Check | A quick sanity check (empty, cut off, repeats), then SignIR. "Unknown" is never shown as OK. | `sanaro99/signir`, called from the service |
| 5. Plan | Timing, question faces (brows up for yes/no, down for wh-), bigger signs when loud and smaller when whispering, mood on the face, pointing to people's spots. | `gensl/pipeline/service/` |
| 6. Sign | Bruce plays recorded sign motion in the browser (Three.js). Words with no sign are fingerspelled. | `gensl/avatar.html`, `gensl/bruce.glb` |

Architecture diagram (December 11, built vs planned): [docs/gensl/architecture.png](docs/gensl/architecture.png)
(SVG beside it). Since then the sign library grew to about 4,200 signs and WLASL shrank to about 145 words, the
"better translation" and "smoother fingerspelling" boxes were built, and a local Unsloth setup was added.

### The sign library

Bruce plays recorded human motion, not computer-made motion. About 4,200 signs come from four sources, each
read by its own adapter (`gensl/pipeline/service/signsources/`):

| Source | Kind | Licence |
|---|---|---|
| Studio Galt (cleaned) | motion capture | CC0 |
| Studio Galt raw takes | motion capture, uncleaned | CC0 |
| 3D-LEX | motion capture | CC BY 4.0 (credit required) |
| WLASL | word videos turned into motion | research / non-commercial only |

WLASL now fills only about 145 words that no motion-capture source has. Those must be replaced before GenSL is
sold. The library itself (about 0.5 GB) is **not in git**; get a copy from the project lead.

## Where everything lives

| What | Where |
|---|---|
| Whole GenSL pipeline (service, extension, avatar, AWS scripts) | this repo, `gensl/` (start at `gensl/pipeline/README.md`) |
| Summer translator research (configs, prompts, results, summer paper) | this repo, `src/aslgloss/`, `configs/`, `paper/`, `docs/` |
| SignIR Check | `sanaro99/signir` (public) |
| Demo website (Bruce + demo page only) | `sanaro99/sign-lang-gen-avatar` (private) |
| Motion library, speech models, `config.json`, API keys | each person's own computer only (git ignores them) |
| Architecture diagram | `docs/gensl/` |
| GenSL paper draft (December 2026) | shared directly by the project lead, not in git |

## Run it on your own computer

- **Windows laptop, one command:** `gensl/pipeline/local/README.md`. Unsloth Studio runs a small Gemma 4 model on
  the laptop's built-in GPU (about 1 second a sentence), then `local/start-local.ps1` starts the service.
- **Any computer:** `gensl/pipeline/README.md` ("Set up" and "Run"). Ollama with `gemma4:e4b` works too, but is
  slower on a CPU (about 6 seconds a sentence).
- **Checks:** `python -m pytest tests -q` in `gensl/pipeline/service/`, `npm run check` and `npm run e2e` in
  `gensl/pipeline/extension/`. GitHub runs them on every change to `gensl/`.
- **Without the full setup:** each GitHub "GenSL" Actions run keeps a ready-to-load extension zip, but it still
  needs the service running locally.

## Decisions already made

- Everything stays free to run. The model is a setting, never hard-coded.
- Bruce (a MetaHuman) is the avatar: upper body only. Hand quality comes first and is never reduced to save size.
- Neighbouring sentences are not fed to the translator (no gain, and they leaked into the gloss). A small
  "memory" of names and places is used instead.
- SignIR rules: missing evidence is "unknown", never "wrong"; the gloss reader never sees the English.
- For the demo stage, research-only data (WLASL) is OK, but every source's licence is noted so it can be swapped.
- If GenSL is ever hosted: the chosen hosted model is Qwen3 235B on Amazon Bedrock (backup DeepSeek V3.2).
  The hosted server is **on hold**; for now everything runs locally.

## Open questions and known problems

- **Does SignIR really catch errors?** All numbers so far are from development data. 150 sealed pairs wait for
  two people to label them blind, then SignIR is scored once. The paper has a blank for this result.
- **Deaf review.** Nobody Deaf has reviewed the signing yet. This is the most important gap.
- **Tempo.** Recorded clips last 0.8 to 2.5 seconds; in real signing a sign takes about 0.3 to 0.5 seconds, so on
  long sentences Bruce falls behind the speaker.
- **YouTube audio download is demo-only.** It is outside YouTube's terms. Before real users: get permission or
  switch to live listening or captions.
- **Licences before any paid product:** WLASL signs (about 145 words) must be replaced; the retrieval example pool
  is built from ASLLRP, which cannot ship in a product; SignIR is GPL-3.0, which matters if it is bundled.
- **Translation errors still seen:** idioms translated word for word, and some phrases mapped to the wrong sign.
- **Hosting.** The AWS scripts are written but not run end to end. The university cloud account lacks the admin
  permissions the first version needs; a "no-admin" version (model on the server) is in an open pull request.

## Next steps (rough order)

1. Try the local setup on real YouTube videos in Chrome.
2. Label the 150 sealed SignIR pairs (two people, blind) and score SignIR once.
3. Get Deaf signers to review Bruce's signing.
4. Fix tempo: shorten signs inside sentences.
5. Replace the remaining WLASL signs and fill common missing signs.
6. A 4-week test with about 20 ASL viewers: captions only vs captions plus GenSL, looking for repeat use and
   meaning errors.
7. Finish the paper once the held-out SignIR result exists.

## Housekeeping

- Work on a branch and open a pull request into `main`; keep `main` runnable.
- Never commit `data/`, `.env`, motion data, speech models, API keys or ASLLRP text. This repo is public.
- Tracked files use roles ("project lead", "advisor") instead of names; see `CLAUDE.md`.
- Old open pull requests from the summer (Spark profile, Sign Bank translations, prototype comparison) are
  stale and can be closed or refreshed.
