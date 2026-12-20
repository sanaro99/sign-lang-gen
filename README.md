# GenSL: turning the speech in online videos into sign language

## What it looks like

<a href="docs/media/gensl-extension-demo.mp4"><img src="docs/media/gensl-extension-demo.webp" width="640" alt="A YouTube video about photographs of Earth taken by astronauts. The 3D signer stands over the right side of the video and signs while the speakers talk. A small note under him says how much of the video is ready."></a>

The extension signing a real YouTube video, recorded on one laptop ([full-size video](docs/media/gensl-extension-demo.mp4),
28 seconds, no sound). This is experimental machine signing that no Deaf ASL signer has reviewed yet.

<sub>Video: [Picturing Earth: Astronaut Photography In Focus](https://www.youtube.com/watch?v=1TtdOVbWjXo) by NASA Earth,
[CC BY](https://creativecommons.org/licenses/by/3.0/). Changed here: shortened, cropped, sound removed, signer added on top.
NASA does not endorse this project. Sign motion: Studio Galt (CC0), [3D-LEX v1.0](https://doi.org/10.17605/OSF.IO/G7U9C)
(CC BY 4.0, adapted) and WLASL (research use only); see the [full credits](gensl/pipeline/README.md#motion-data-credits).</sub>

GenSL is a browser add-on that listens to a video and shows a 3D signer next to it, signing what is being said in
American Sign Language (ASL).

Captions help, but they are written English. For many Deaf people ASL is the first language and English is the
second, so reading captions all day is extra work. GenSL tries to close that gap.

> **This is a research prototype.** It works from start to finish, but no Deaf signer has reviewed the signing yet.
> Please don't rely on it as finished or correct ASL.

## See it move

<img src="docs/signing-demo.webp" width="480" alt="The 3D signer signing three short sentences: &quot;Hello, I am Deaf&quot;, &quot;I don't understand&quot; and &quot;Thank you&quot;. The written signs light up one by one below.">

*Recorded from our demo page, which knows only a few rough, hand-made signs. The full setup plays recorded human
signing instead.*

## The big picture

The project is split across three repositories. The colored boxes are the parts in **this** one.

![Six steps from a video's speech to signing: listen, write it down, translate, check meaning, plan, sign. This repository covers every step except checking the meaning, which the signir repository does. A separate repository holds the demo web page.](docs/how-it-fits.svg)

| Repository | What it does, in one line |
|---|---|
| **sign-lang-gen** (you are here) | The main project: hears the video, translates it, plans the signing and shows the signer |
| [signir](https://github.com/sanaro99/signir) | The fact-checker: makes sure the translation didn't change the meaning |
| [sign-lang-gen-avatar](https://github.com/sanaro99/sign-lang-gen-avatar) | The demo page: shows the same 3D signer in an ordinary browser tab |

## What happens to one sentence

Say someone in a video says *"I don't understand."*

1. **Listen.** The add-on picks up the sound, once you allow it.
2. **Write it down.** The speech becomes an English sentence. We also note the tone: loud, quiet, or asking a question.
3. **Translate.** An AI model turns the English into *gloss*, a written list of signs: `ME NOT UNDERSTAND`.
4. **Check the meaning.** [signir](https://github.com/sanaro99/signir) compares the two. Is the "not" still there? If
   something looks wrong, we translate again and keep the best version.
5. **Plan.** We decide how to sign it: how fast, how big, and what the face does. In ASL the face is part of the grammar.
6. **Sign.** The 3D signer plays real recorded human movement for each sign. A word with no recorded sign is spelled
   out letter by letter.

For a more detailed drawing, see the [full architecture diagram](docs/gensl/architecture.png) (December 11; the sign
library has grown since).

## What we learned

This repository also holds the research behind step 3, which rebuilds and tests part of a
[2025 study on sign language generation](https://doi.org/10.1145/3706598.3713855).

- **Good examples matter a lot.** Showing the AI the 50 past translations most similar to each sentence, instead of the
  same 8 every time, raised our "did it pick the right signs?" score from 0.54 to 0.67 (1 is perfect).
- **Neighboring sentences didn't help.** Also showing the AI the sentences before and after made no measurable difference.
- **Scores don't tell the whole story.** A translation can score well and still lose a "not" or change a number. That is
  why we built signir.

## What it can't do yet

- **No Deaf review so far.** This is the biggest gap and the most important next step.
- **Gloss is not ASL.** It is a written shorthand that loses facial grammar, movement and the use of space.
- **The signer can fall behind.** On long sentences our recorded signs play slower than a person would sign them.
- **Some parts are for research only.** A few signs and examples come from sources that don't allow commercial use, and
  downloading a video's sound ahead of time is outside YouTube's terms. These must be replaced before any real release.

## Try it

| I want to... | Go here |
|---|---|
| Run the whole thing on my computer | [Setup guide](gensl/pipeline/README.md), or the [short Windows version](gensl/pipeline/local/README.md) |
| Learn how to use the browser add-on | [Add-on guide](gensl/pipeline/extension/README.md) |
| Repeat our translation experiments | [Translator guide](docs/translator-guide.md) |
| Run the large experiment on a DGX Spark (a desktop AI computer) | [DGX Spark guide](docs/DGX_SPARK_RUN_GUIDE.md) |

The recorded signs, speech models and research data are not included here, because of their size or their licenses. The
guides explain how to get them.

## What's in this repository

| Folder | What you'll find |
|---|---|
| [`gensl/`](gensl/README.md) | The working product: the browser add-on, the app behind it, and the 3D signer |
| `src/`, `prompts/`, `configs/`, `scripts/` | The English-to-gloss translator and its experiments |
| `results/`, `paper/` | What we measured, and the paper about the translator |
| `docs/` | Guides, decisions and background reading |

Joining the project? Start with [HANDOFF.md](HANDOFF.md): what is built, what is planned, and the open questions.

## Words you'll see

| Word | Meaning |
|---|---|
| **ASL** | American Sign Language, a full language with its own grammar. It is not English on the hands |
| **Gloss** | Signs written down as capitalized words, such as `ME NOT UNDERSTAND` |
| **Fingerspelling** | Spelling a word letter by letter with the hand |
| **Non-manual markers** | Grammar shown without the hands, such as raised eyebrows for a yes/no question |

## Credits and license

An independent study at the University of Washington Information School. Our code is free to use under the
[MIT license](LICENSE). That does not cover the datasets, recorded signs, 3D character or papers we build on. Their
sources and rules are in [ATTRIBUTION.md](ATTRIBUTION.md), the [setup guide](gensl/pipeline/README.md#motion-data-credits)
and the [3D signer's page](gensl/README.md).
