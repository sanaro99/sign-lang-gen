# How the voice shapes Bruce's signing

The captions decide which signs Bruce makes. The video's own audio, captured by the extension, decides how he
makes them. Every number below is a starting point for review by Deaf ASL users, not a finding about this avatar.

## What is measured (service/voice/features.py, delivery.py)

Every 10 ms: loudness, pitch and spectral tilt (how bright or strained the voice is). Per sentence, compared with
the same speaker's running baseline: voice level (whisper, soft, normal, raised, shout), speaking rate, pitch rise or
fall at the end, energy ("arousal"), pauses, hesitations, and which words were stressed.

## What each measure changes (service/voice/plan.py, avatar.html)

| Voice | Hands and arms | Face and body |
|---|---|---|
| Shouting | Signs bigger and tenser; hands move toward the viewer (+9 cm), up (+7 cm) and to the dominant side (+8 cm); not shorter | Eyes wider, lips parted and stretched; emotion shown 30% more strongly |
| Raised | About half of the shouted change | About half |
| Whisper | Signs smaller (x0.6); hands pulled in toward the chest (-4 cm), down (8 cm) and to the side | Lips held close, eyes slightly narrowed, shoulders drawn in, upper body rounds a little; emotion shown 30% less |
| A stressed word | That sign bigger, tenser, held longer, raised and a little forward | (the translator is told which words were stressed) |
| Speaking rate | Tempo follows, within 0.8x to 1.3x | |
| Pauses, hesitations | Holds; blinks and nods at sentence ends; a "thinking" face on hesitations | |
| Happy, sad, angry (text and voice energy) | Size and tension rise a little with energy | Smile, frown, pressed lips, under the grammar |

**Questions.** Raised brows, head forward and wider eyes for yes/no questions; furrowed brows, head forward and
raised cheeks for wh-questions. A question is detected from the "?" when there is one, and also without it, since
speech captions often drop it: a wh-word then an auxiliary ("where are you from"), an auxiliary then its subject
("did you eat"), or an auxiliary-first sentence whose pitch rises at the end. Rising pitch on its own never makes a
question, because many English speakers rise at the end of statements.

**Grammar beats emotion and voice level on the brows.** The voice-level face uses no brow channels at all, and
emotion can strengthen a grammatical brow but never reverse it.

## How the arm reach works (avatar.html, reachArms)

Each sign carries a signing-space offset in metres (forward, down, side). Bruce re-solves each arm at the shoulder
and elbow so the wrist lands on the moved point, and the hand keeps its exact orientation and finger pose, so
handshapes and palm direction never change. Signs made on or near the body (chin, forehead, chest) keep their
contact: the offset fades out when a fingertip is within a few centimetres of the head or chest. A hand resting low
at the side does not move. Two hands close together share one weight so they stay together.

## Sources

- Emmorey, Gertsberg, Korpics and Wright (2009), *The influence of visual feedback and register changes on sign
  language production*, Applied Psycholinguistics 30:187-203. Shouted ASL: forward extent 79 -> 168 mm, height
  +101 mm, dominant side +82 mm, speed +53%, duration +11%. (The shouted rise is kept to 70 mm here so raised hands
  do not cover the face.)
- Crasborn (2003), as summarised by Emmorey et al. (2009): whispered signing is smaller, lower, to one side.
- Wilbur and Schick (1987); Wilbur (1999, 2009, Language and Speech 52:245-285): stressed signs are raised and
  faster at their peak; final lengthening, blinks at phrase ends, nods for emphasis; signers slow down mainly by
  lengthening signs.
- Dachkovsky, Healy and Sandler (2013), *Visual intonation in two sign languages*, Phonology 30:211-252: ASL
  yes/no questions brow raise (100%) with head forward (70%); wh-questions brow furrow with cheek raise (79%).
- Weast (2008), *Questions in American Sign Language*: brows carry grammar and emotion at once.
- Chua et al. (2025), arXiv 2505.08072: Deaf signers describe excited signing as bigger and faster.

## Known limits

- The speaker's emotion comes from voice energy plus the words (VADER). A voice-emotion model (for example
  emotion2vec+) is not added: its licence needs checking first.
- How spoken loudness should become ASL style is a judgement call. It needs Deaf reviewers and the viewer study.
- Raising the arm high still creases the jacket at the shoulder (an existing mesh issue).
