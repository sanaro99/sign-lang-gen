# Translation test sentences

`captions-dev.jsonl`: 48 English sentences written for this project (2026-12-12) in the style of YouTube
speech captions: contractions, negation, numbers, questions, names, idioms, passive voice, long sentences.
They have no reference gloss. Use them with `service/tools/eval_translation.py` to compare translator settings
by speed, SignIR alarms, signs Bruce can play, and by reading the outputs. They are development sentences:
they were seen while building the plain-English and best-of-several steps, so they are not a held-out test.
Authored English, not natural ASL data; free to share.

## Results, 2026-12-12 (gemma4:e4b on a laptop CPU, retrieval k=8, sign library and discourse memory on)

Three sets: these 48 caption sentences, the 12 sentences of the demo clip, and 84 ASLLRP test sentences from 14
documents (development data, already used in the summer; only aggregates are reported here). chrF and BLEU are
against the ASLLRP reference glosses. "Alarmed" counts sentences where SignIR raised a meaning alarm on the
signed gloss; SignIR also helps pick, so that column flatters the picking settings. chrF is the independent measure.

| setting | ASLLRP chrF | ASLLRP BLEU | chrF gain per sentence (P better) | caption alarmed / 48 | ASLLRP alarmed / 84 | model calls per sentence | seconds, 90th pct (captions / ASLLRP) |
|---|---|---|---|---|---|---|---|
| today (one gloss) | 33.2 | 3.8 | 0 | 6 | 12 | 1 | 7.1 / 10.3 |
| rules only | 33.7 | 4.7 | +0.8 (0.98) | 7 | 11 | 1 | 6.9 / 10.1 |
| **pick up to 3, samples (new default)** | 34.0 | 4.9 | **+1.7 (0.995)** | 3 | 5 | 1.5-1.6 | 11.0 / 16.8 |
| pick up to 3, rewrite + fix + samples | 34.1 | 4.9 | +1.4 (0.994) | 2 | 4 | 1.6-1.8 | 18.7 / 28.6 |
| same, SignIR not used to pick | 33.2 | 4.7 | +0.4 (0.89) | 7 | 12 | 1.2-1.6 | 7.8 / 24.7 |
| always 3 glosses | 34.2 | 5.5 | +1.5 (0.99) | 2 | 4 | 3.3 | 19.1 / 29.9 |

- Most sentences (about 2 in 3) keep their first gloss and cost nothing extra; the rest pay for 1-2 more calls.
  A sampled gloss is cheaper than the first one because Ollama reuses the cached prompt.
- The plain-English rewrite was asked for 33 hard sentences and kept 25 (the rest came back unchanged, one dropped
  a question); it costs about 3 s. It did not beat sampling on chrF, so it is off in the default order.
- The pick's gain comes from SignIR: without it the gain mostly disappears.
- The best possible pick per sentence (oracle) would reach 42.6 sentence chrF against 38.3 today, so a better
  judge could gain much more than this simple one.
- Small sets, automatic scores, gloss references that are not the only right answer, no Deaf review. Treat it as
  "better on the evidence we have", not as proof the signing is better.
