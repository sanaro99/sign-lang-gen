# Natural signing motion (December 2026)

Bruce's signing looked uncanny at times, mostly in the fingers. This note records what we compared him with, what
we found, what `avatar.html` now does about it, and what is still open. Experimental machine signing, pending Deaf
ASL review: nothing here has been judged by Deaf signers yet.

## What real continuous signing looks like

We studied multi-sentence signing frame by frame (storytelling, news signing and a fingerspelling practice video,
stepped at 1/15 s), plus published measurements:

- **Signs in a sentence are short and flow together.** Transitions take about 0.1 to 0.3 s. The hands stay in
  signing space between signs, and the next handshape is already forming while the hand travels.
- **The weak hand rests, it does not drop.** During one-handed signs the non-dominant hand stays near the waist in
  front of the body, or stays up if a two-handed sign follows soon. It does not swing down to the side and back.
- **Fingerspelling happens in one place.** The hand stays near the shoulder; the arm hardly moves; the wrist turns
  only for letters that face another way (G, H, P, Q). Fluent spellers make 3 to 4 letters a second, with
  hold-to-hold transitions of about 220 to 320 ms, and the last letter is held a little longer (Jerde, Soechting
  and Flanders 2003, https://pmc.ncbi.nlm.nih.gov/articles/PMC6742053; Wilcox 1992). Coarticulation spans about
  half a second: the thumb and wrist move toward the next letter early.
- **Fingers move smoothly.** Real fingers change shape fast in transitions, but they do not flicker or jump.

## What we found in Bruce

Measured on the 12-sentence replay demo (`pipeline/motion-assets/demo/plans.json`, 30 frames a second):

| Problem | Cause | Size (before) |
|---|---|---|
| Arm swings between letters | Each letter clip was recorded on its own, at its own arm position | the wrist travelled 0.82 m per second of spelling |
| Shaky, jumpy fingers in video-made signs | Fingers are guessed from one ordinary video; when the hand blurs, the guess flips | finger jerkiness about 2x mocap; YEAR's little finger jumped about 115 degrees in one frame and back |
| Weak hand drops to the side and back | One-handed mocap clips record the weak arm hanging straight down | about 2.3 m of up-and-down weak-hand travel per sentence |
| Handshape changes late | Joins blended fingers and arms together, so the new handshape appeared only on arrival | |
| Impossible finger twists | A few video signs (SHE) twist a finger joint near 180 degrees, so a join spins it | 154 degrees in one frame (AND to SHE) |

## What `avatar.html` does now

All of it is general (no per-sign fixes) and can be switched off with `?nonatural` to compare.

1. **Clip clean-up** (`cleanClip`). Video-derived clips: glitches of up to a few frames are found (a pose far from
   the midway of its neighbours while some joint of that hand moves implausibly fast) and replaced by a blend of
   the good frames around them; then one- and two-frame flicks are removed (medoid of 5, so each frame stays a real
   recorded pose); then a short zero-lag smoother (Savitzky-Golay) runs on fingers, wrist and arm; finger joints
   are kept within anatomical limits (twist 25 degrees, bend 110 degrees from rest). Mocap clips only get a
   5-frame smoother on the fingers, which keeps real wiggles (APPLAUSE). The handoff now says which kind each clip
   is (`sourceKind`, from `voice/motion.py`); clips without it count as mocap.
2. **Handshape leads the hand.** In every join the fingers start toward the next handshape a little before the arm
   leaves and arrive before the arm does, without moving any faster than before.
3. **Steady weak hand.** One-handed signs (mocap clips that record only the right hand, and fingerspelled words)
   no longer use the recorded hanging weak arm. Between two-handed signs at most 1.4 s apart the weak hand stays
   up; otherwise it settles half way down in front of the body, with the fingers relaxed.
4. **Fingerspelling in one place.** Each word gets one wrist spot (the average of its letters), the arm is solved
   to keep the wrist there (each letter keeps its own hand orientation and finger shape), the hand drifts 2.5 cm
   toward the dominant side over the word, letters spend half their time moving into the next one, and the last
   letter is held 1.5 times as long.

## Measured change (same 12 sentences, before and after)

| Measure | Before | After |
|---|---|---|
| Wrist travel while fingerspelling (m per second) | 0.82 | 0.11 (-87%) |
| Finger jerkiness in video-made signs | 2.17 | 1.45 (-33%) |
| Finger jerkiness in mocap signs | 1.16 | 1.07 (-8%) |
| Finger jerkiness between signs | 1.41 | 1.25 (-12%) |
| Weak-hand up-and-down travel per sentence (m) | 2.29 | 2.04 (-11%) |
| Largest single-frame finger turn, average over sentences (degrees) | 72 | 59 |
| Worst single-frame finger turn (degrees) | 150 | 89 |

Jerkiness is the mean change in a finger joint's per-frame turn (degrees per frame, per frame) at 30 frames a
second. The measuring and rendering scripts are not part of the repository; the videos are in the project's
files (`reports/bruce-natural-motion-2026-12-11/`). The first six rows come from the run before the finger
limits in step 1 were added; the last row is after them.

## Still open

- **Tempo.** Clips play at about 0.6 of their dictionary length (0.8 to 2.5 s a sign). Real signs in sentences
  take 0.3 to 0.5 s. Faster playing needs the planner (`voice/plan.py`, `voice/motion.py` `CITATION_TEMPO`) and
  the speech-time budget, and dictionary repetitions would need trimming. This is the biggest remaining gap.
- **Fingerspelling height.** Bruce spells with the arm fairly far forward; signers spell closer, beside the
  shoulder. The wrist spot could be pulled toward a standard place.
- **Body and head.** Video-made signs have no torso or head motion. Signers' heads and shoulders move with the
  signs. A small procedural follow could help.
- **Weak hand in video signs.** Video sources claim both hands for every sign, so the steady weak hand only
  applies to mocap one-handed signs and fingerspelling.
- **Deaf review.** None of this has been checked by Deaf signers.
