# The working product: from speech to a 3D signer

This folder holds everything needed to watch a video with a 3D signer next to it. To see how it connects to the rest of
the project, start with the [main README](../README.md).

## What's here

| File or folder | What it is |
|---|---|
| [`pipeline/`](pipeline/README.md) | The app that listens, translates, checks and plans, plus the browser add-on. **Start here to run it** |
| `avatar.html` | The 3D signer itself, shown in a web page |
| `example.html` | A tiny version of that page with a few sliders, good for a first look |
| `driver-example.html`, `sample-captions.json` | An example of another program telling the signer what to sign |
| `bruce.glb`, `textures/` | The 3D character: body, face, clothes and hair |
| `tools/` | Scripts that prepared the 3D character |

## See the signer in one minute

You don't need the full setup just to look at the 3D signer. From this folder, run:

```bash
python3 -m http.server 8000
```

Then open <http://localhost:8000/avatar.html>. Double-clicking the file won't work, because browsers block it from
loading the 3D character.

On its own, this page knows only 8 rough, hand-made signs. The full library of about 4,200 recorded signs comes with the
[full setup](pipeline/README.md).

## Can we use this character?

Yes, including in a product, with limits. The character was made with Epic's MetaHuman Creator. It is free for anyone
with under $1 million a year in revenue, and **it must not be used to train or improve AI models**. Check
[Epic's license page](https://www.metahuman.com/license) again before any launch, because the terms can change.

## For developers

- [Controlling the signer from your own program](DRIVING.md)
- [How the 3D character is built, its quirks and how to rebuild it](MODEL-NOTES.md)

This work began in the [sign-lang-gen-avatar](https://github.com/sanaro99/sign-lang-gen-avatar) repository and moved here
on December 12, 2026, with its full history. That repository now holds only the demo page. Recorded signs, speech models
and personal settings stay on each person's own computer and are not stored here.
