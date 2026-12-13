# Translation test sentences

`captions-dev.jsonl`: 48 English sentences written for this project (2026-12-12) in the style of YouTube
speech captions: contractions, negation, numbers, questions, names, idioms, passive voice, long sentences.
They have no reference gloss. Use them with `service/tools/eval_translation.py` to compare translator settings
by speed, SignIR alarms, signs Bruce can play, and by reading the outputs. They are development sentences:
they were seen while building the plain-English and best-of-several steps, so they are not a held-out test.
Authored English, not natural ASL data; free to share.

## Results, 2026-12-13 (gemma4:e4b on a laptop CPU, retrieval k=8, sign library and discourse memory on)

Three sets: these 48 caption sentences, the 12 sentences of the demo clip, and 84 ASLLRP test sentences from 14
documents (development data, already used in the summer; only aggregates are reported here). chrF and BLEU are
against the ASLLRP reference glosses. "Flagged" counts sentences where SignIR raised a meaning alarm on the
signed gloss; SignIR also helps pick, so that column flatters the picking settings. chrF, and reading the
outputs, are the independent checks. Second run, after fixes made from reading every caption output of the first.

| setting | ASLLRP chrF | ASLLRP BLEU | chrF gain per sentence (P better) | flagged: captions /48, demo /12, ASLLRP /84 | model calls per sentence | seconds, median / 90th pct (ASLLRP) |
|---|---|---|---|---|---|---|
| today (one gloss) | 33.2 | 3.8 | 0 | 6, 1, 12 | 1 | 7.0 / 10.3 |
| rules only | 33.7 | 4.7 | +0.8 (0.98) | 7, 1, 11 | 1 | 6.7 / 10.3 |
| **default: rules + pick up to 3 (drop-not, fix, sample)** | 33.9 | 4.8 | **+1.1 (0.98)** | **2, 0, 5** | 1.4-1.6 | 7.2 / 20.2 |
| pick up to 3, samples only | 33.8 | 4.8 | +1.5 (0.98) | 3, 1, 6 | 1.4-1.6 | 7.2 / 15.7 |
| pick up to 3, rewrite + fix + samples | 33.9 | 4.8 | +1.2 (0.99) | 2, 1, 5 | 1.5-1.8 | 7.2 / 28.0 |
| same, SignIR not used to pick | 33.2 | 4.7 | +0.4 (0.88) | 7, 1, 12 | 1.2-1.6 | 6.9 / 26.5 |
| always 3 glosses | 34.0 | 5.4 | +1.3 (0.98) | 2, 1, 5 | 3.3 | 10.5 / 29.4 |

What reading the outputs showed (first run), and what was changed:
- "is going to pick up" and "gonna make" came out as DEPARTURE or GO; the rules now turn "am/is/are going to
  <verb>" into "will <verb>" (fixed in run 2).
- Spelling out "Why didn't you" as "Why did you not" made the translator drop the NOT; a negative contraction
  before its subject is now left alone (fixed).
- "Pepper is very shy, but he loves children" got an added NOT in all four candidates; a free "drop-not"
  candidate (no model call) now removes a NOT that SignIR flags and no English word implies (fixed).
- The "fix" candidate (asked again with the problem named) restored dropped numbers (92, 12, 5,000), which
  sampling did not, so it is in the default although samples-only scores slightly higher on chrF.
- Still wrong, not fixed by picking: "figured out" -> COUNT-ON, "she didn't call me" -> CALL-OFF (a sample with
  fewer unplayable words beat a better one), "piece of cake" glossed word for word.
- About 2 in 3 sentences keep their first gloss and cost nothing extra. The rest pay for 1-2 more calls, so the
  slowest tenth of sentences take about 17-20 s instead of 7-10 s.
- The plain-English rewrite was kept for 26 of 34 hard sentences (about 3 s each) but did not beat the others,
  so it is an option (`choose.order`), not the default.
- The best possible pick per sentence (oracle) would reach 42.5 sentence chrF against 38.3 today: a better judge
  could gain much more than this simple one.
- Small sets, automatic scores, gloss references that are not the only right answer, no Deaf review. Treat it as
  "better on the evidence we have", not as proof the signing is better.
