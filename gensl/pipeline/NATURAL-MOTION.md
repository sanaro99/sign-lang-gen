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
   are kept within what each joint can do (see "Fingers, wrists and sleeves"). Mocap clips only get a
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

## Hands and arms stay outside the body

Added 2026-12-21. The recorded signers have other body proportions than Bruce, and wear no thick jacket. So on many
signs his hand sank into his chest or face, his forearm into his side, or one hand passed through the other. The moves
between signs had the same problem, because they are plain blends from one pose to the next.

`avatar.html` now has a last step, after the pose of each moment is set. It knows the shape of Bruce's body, neck and
head, and treats his arms, palms and fingers as rounded rods. Where two of these overlap, it moves the wrist and elbow
just far enough to clear. What the hand does stays as recorded: which way it faces, its handshape and its timing. Signs
that touch the body or the other hand still touch. The step looks a quarter of a second ahead, so the hand is guided
round instead of jumping. `?nocontact` switches it off to compare.

Measured on every sign in the library (4,204, each played on its own), and on 700 sentences of six random signs:

| | Before | After |
|---|---|---|
| Signs with an overlap deeper than 1 cm | 2,804 | 29 |
| The same, not counting sleeve cloth at the elbow | 2,429 | 19 |
| Moments between signs (30 a second) with a hand over 1 cm inside the body, face, other hand or sleeve | 931 | 12 |
| Sentences with an overlap deeper than 1 cm anywhere | 697 | 36 |

"Deeper than 1 cm" is on top of a small allowance for soft skin and cloth: 4 mm for hands, 8 mm for sleeves, 20 mm at
the elbow. Half of the moved signs move by about 4 cm or less at their largest; the most is 26 cm (a hand that was deep
inside the chest). These numbers come from the same simplified shapes the step itself uses. The jacket's
chest comes 2 to 4 cm forward when the arms come up, and the step follows that.

Hands still touch where they should: of the 930 signs where a hand was more than 1 cm inside the body or face, 865 end
up with that hand resting within 1 cm of it.

A separate check on the real 3D surface, at 226 moments (most of them picked because they overlapped), agrees for
most of it. Hands more than 1 cm inside each other went from 48 moments to 3, and hands inside the head from 26 to 0. Hands more than 1 cm inside the jacket went
from 43 to 15, and the deepest from 13 cm to 2.2 cm, so a hand can still press into the cloth a little. For sleeves it
still reads up to 5 cm near the armpit, where the jacket's arm and body are one piece of cloth.

It was also run on 75 sentences made from three ordinary YouTube videos (638 signs, 22,417 moments at 30 a second).
Before, most of them had overlaps deeper than 1 cm; after, two sentences had one, for 3 moments together.

Two library problems turned up on the way. Five signs (ATTRIBUTE, AUCKLAND, ATHEN'S-GREECE, ASSITANT, AUDITORY) were
recorded facing the other way, which folded Bruce's shoulders through his chest; they are now turned round first. One
recording (CAMPING) is empty and stopped the whole sentence; it is now treated as missing, so a related sign (CAMP) is used.

## Fingers, wrists and sleeves

Added 2026-12-21. Up close, bent fingers looked lumpy, the upper arm narrowed in the middle like an hourglass, some wrists
looked turned the wrong way round (SAINT), and some fingers were folded backward. These were four separate faults.

| What you saw | Cause | What the page does now |
|---|---|---|
| Lumpy fingers, hourglass sleeves | Skin and cloth hang partly on about 100 small helper joints. Unreal moves them with rules that are not in the exported file, so here they stood still. The whole turn of the arm also landed in one spot, and the two sleeve layers were attached differently | At load, the helpers' share goes back to the main joints and is evened out. Every frame, the turn is spread from shoulder to elbow and from elbow to wrist, and both sleeve layers bend together |
| SAINT's wrist | The recording puts Bruce's elbow high and out with the palm up, so his forearm had to turn about 140 degrees. A person manages 80 to 90 and lets the elbow sink. Why the recording reads like this on Bruce is not known | Past the range the studio signs normally use, the elbow swings down round the line from shoulder to wrist, only as far as his body and other arm allow. The hand keeps its place and direction |
| Thumbs and fingers bent the wrong way | Only in the 145 signs read from ordinary video, where the depth of a finger is a guess | Each finger joint has its own limits for bend, spread and twist. Studio signs get a wide limit that changes under 0.5% of their joint moments |
| Closed fingers folded back over the hand | One video cannot tell toward the camera from away from it. In EACH, a steady fist flips to 95 degrees backward for a few frames | If the hand is mostly closed in the clip's other moments, a knuckle bent back more than 45 to 70 degrees is folded into the palm by the same amount. Otherwise it is only straightened |

The first cause was checked by posing one joint at a time: with the file's own weights a plain fist is already lumpy.

**What research says.** Epic's own MetaHumans do this with [swing and twist joints](https://dev.epicgames.com/documentation/metahuman/authoring-swing-and-twist-in-maya)
and [pose rules](https://dev.epicgames.com/documentation/metahuman/metahuman-body-riglogic-unpacking-in-unreal-engine) that
run inside Unreal. Three.js has the basic way of bending skin only (each point follows up to four joints), and no ready-made
replacement. Splitting swing from twist and spreading the twist along the limb is the
[usual cure](https://www-old.cs.utah.edu/~ladislav/kavan12elasticity/kavan12elasticity.pdf) within that method, and is what
this page does. Skin that bulges or cloth that folds would need the Unreal rules rebuilt by hand, or a cloth simulation.

**What changed, measured.**
- The elbow is lowered in 113 of 1,404 signs checked (8%), and in 1.7% of their moments. In SAINT it now hangs by his side;
  the forearm's turn itself only drops from about 146 to 136 degrees.
- The overlap checks above were repeated. Slightly more signs overlap by over 1 cm than right after that step was added: 42
  instead of 29 of 4,204 signs, and 40 instead of 36 of 700 sentences. The 75 sentences from YouTube videos are as before (two, briefly).
- On the real 3D surface at the same 226 moments, sleeves more than 1 cm inside the body went from 139 moments to 81, and
  hands more than 1 cm inside the jacket from 15 to 12. Hands inside each other: 4 instead of 3.
- Playing is as smooth as before (about 17 ms a frame). Evening out the skin adds about half a second when the page loads.

**Known limits.**
- On very sharply bent arms, swinging the elbow hardly changes the forearm's turn, so a few signs still turn too far (BAIT,
  BARTER, COURSE, DIVISION).
- Limits make a video-made hand possible, not right. The 31 most affected signs were compared by eye with their source videos,
  and the "mostly closed" rule (40%) was chosen on those same signs. Fists now read as fists (EACH, ENGAGEMENT, CATCH, DRAG,
  DRAW). DEPRESSED, DUE, CANDLE and BORROW stayed wrong, because the video step misread them. They are now corrected with
  written descriptions (next section). Other video signs may still need one.
- In a few signs (NOTICE, ERASER, DEAD) the recorded hand turns 30 to 65 degrees a frame, past a half turn from the elbow. The
  sleeve then swings round to the other side in one frame.

## Signs from written descriptions

Added 2026-12-21. A video shows well when and where the hands move, but the computer has to guess finger bends, palm
direction and depth. People can write exactly those things down. So a sign can now be described in words, and Bruce's
motion is built from the words and the recording together (`service/signsources/described.py`):

| Part of the sign | Comes from |
|---|---|
| Timing, and movement across and up or down | The recording |
| Handshape | The description names it; the finger pose is copied from a clean studio recording of another sign |
| Which way the fingers point and the palm faces, also when they turn | The description |
| Place, distance from the body, what touches what | The description, worked out on Bruce's own body |

BORROW, for example, reads: both hands in the K shape, fingers from "in and forward" to "up and a little in", palms in,
the strong hand's little-finger side on the weak hand's thumb side all along, moving back 5 cm.

**The first four signs.** The words were written by watching each recording frame by frame, so they fit the version of the
sign in that recording. Handshapes, number of hands and hand contact agree with the ASL-LEX 2.0 database for all four.
- DUE, CANDLE and BORROW are built this way. In CANDLE the video step had given the pointing hand the other hand's shape.
- DEPRESSED plays a studio recording that was in the library all along under DEPRESS (the same sign in ASL-LEX), cut to
  its downward movement. It is also described, as a test:
  built from words and the video, its palms face within 11 degrees of the studio recording (from the video alone they were 121
  to 149 degrees off), and its fingers bend within 24 to 29 degrees on average (43 to 53 before).
- The same test for DUE, against an uncleaned studio take of OWE: the flat hand is much closer (19 degrees off on average
  instead of 92), the pointing hand about the same (41 instead of 45; that take bends the pointing finger). Its hands also
  point differently from OWE's, by about 60 degrees for the pointing hand; there the words follow the DUE video.
- Touching fingertips land within 1 mm of their target before the page's overlap step. In 100 sentences with the four signs
  between random others, one overlapped by more than 1 cm: 1.7 cm for one moment, while moving from SOAP into CANDLE. In
  DUE the video alone had put a hand 16 cm inside Bruce's body.

**33 signs now.** 29 more were added the same day: DAD, BULL, TO, FROM, OFTEN, DOLLAR, INTERESTING, CATCH, LITTLE-BIT,
EARRING, MUSTACHE, TWIN, RAT, GALLAUDET, BROKE, DISGUST, EAST, EASTER, ELEVATOR, THEMSELVES, REMOTE-CONTROL, GATHER,
DISCOUNT, DON'T-WANT, APPETITE and BINOCULARS from a recording and words, and three with no recording at all:
- SEASON, from two written guides that agree (a fist circles once beside the flat palm, then lands on it).
- OIL, from one guide and ASL-LEX's codes for the same sign (thumb and middle finger pull down from the edge of a flat hand).
- INTERNATIONAL, from watching one WLASL video. The computer had found the raised hand in only 31% of its frames, too few
  to use its motion.

20 of the 33 have an entry in ASL-LEX 2.0 to check the handshape, number of hands and contact against. The other 13 do not:
they rest on the video or guide alone.

The words can now also name places on the face, say whether a touch comes last, first or all along, and ask for
taps and circles. A hand that is not described hangs at the side. In 132 sentences with the described signs between random
others, one overlapped by more than 1 cm: 1.2 cm, for one frame, moving from CHURCH into CATCH.

**49 words play a studio take of the same sign.** For BIKE, CHOOSE, DURING, EACH, PRESENT and 44 others the library had
only a take estimated from video, but also a clean studio take under another word (BICYCLE, PICK, WHILE, EVERY, CURRENT). Each
pair is listed as one sign in ASL-LEX or the ASLLRP Sign Bank (three are two forms of one word, such as ERASER and ERASE; TYPE
plays KIND, because its video shows typing and the word nearly always means "kind of"),
and was accepted only after looking at the studio take next to the
video; about as many pairs were turned down because the movement differed (TO and UNTIL, OFTEN and FREQUENTLY). The
list is `CLEANER` in `service/voice/wordforms.py`.

**Known limits.**
- The project team wrote the descriptions and compared them with the videos frame by frame; nobody on it is a fluent signer.
  They are provisional until a Deaf signer has checked them. Every such clip carries `checkedByDeafSigner: false`, and what
  it was made from, in the library's index.
- Still wrong or rough, for a next round: APPROVE, ASSISTANT, BERRY, BUFFALO, CANDIDATE, CAPTION, CARDS, CATERPILLAR, CHAIN,
  CURRICULUM, DIME, DINING-ROOM, DINNER, DOLPHIN, DRAG, DRUM, ENGAGE, FISHING, HIPPOPOTAMUS and PERIOD (all from video). In
  EARRING and BROKE the elbow sits higher than the signer's.
- A new handshape needs one clean clip that holds it (23 so far).
- The words cover hands and arms, not the facial expression, and one movement per sign: signs in two parts (DINNER) cannot be
  described yet.
- A description only fits the version of the sign in its recording. Other regions may sign it differently.

## Still open

- **A few signs still overlap for a moment**, mostly where the arms cross or the
  hands change sides (RAGE, STICKY, QUIT, BLACK-PANTHER), or where the elbow is pressed to the side (CHEMO, ARM). The deepest
  is 4.6 cm. A hand that goes from the front of the body to behind the back (PANT, then BOW-SALUTE) still passes through
  the side, quickly.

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
