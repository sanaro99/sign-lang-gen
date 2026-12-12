# Studio Galt raw takes: replacing the WLASL video signs (2026-12-12)

## Why

About 1,030 of Bruce's words played from WLASL videos turned into motion with MediaPipe. Those clips are rough
(fingers are guesses from small web videos, depth is estimated) and WLASL allows only research and
non-commercial use.

## What we looked at

| Option | Licence | ASL signs | Quality | Verdict |
|---|---|---|---|---|
| Studio Galt **Raw Mocap** folder | CC0 | ~12,700 names (A to Z), ~21,700 plain cuts | Xsens suit + StretchSense gloves, same signer as the cleaned archive, uncleaned | **Used** |
| Studio Galt cleaned dictionary | CC0 | ~2,100 (A to E, growing daily) | best | already first |
| 3D-LEX v1.0 | CC BY 4.0 | ~700 with motion | gloves, rougher | already used |
| PopSign ASL v1.0 | CC BY 4.0 | 250 (children's words) | phone selfie video | video again; small |
| ASL Citizen (Microsoft) | research only, no redistribution | 2,731 | webcam video | not allowed commercially |
| Sem-Lex, How2Sign, CLERC Epee, MS-ASL | non-commercial or unclear | large | video / keypoints | no |
| CUNY ASL mocap corpus | ask the authors | continuous stories | mocap | not isolated signs |
| Better pose from video (WiLoR, HaMeR, RTMW) | MANO hand model is non-commercial; RTMW Apache | - | better hands than MediaPipe, still estimates | keeps the WLASL licence problem |

Measured motion beats any estimate from video, and the raw folder covers 885 of the 1,030 WLASL words.

## How the raw takes are read

- `tools/fetch_studio_galt_raw.py` makes a blobless clone (file list only), picks the wanted plain cuts (words
  now played from WLASL, plus `picks.json`), sparse-checks out just those files and converts each to Mixamo
  pose JSON at 60 fps with `tools/fbx_to_pose_json.mjs`. The `_frames_` re-cuts are skipped: they have no
  finger bones.
- `signsources/studio_galt_raw.py` names each take by the archive's rules (`Help 2` is HELP, take 2). With
  `picks.json` (glosses picked by subtitle frequency, some senses picked by hand: THANK plays "Thank You"), a
  take also plays for the picked word, after any take named for that word.
- Order: cleaned Studio Galt, 3D-LEX, raw takes, WLASL.

## Clean-up, and how it was chosen

Studio Galt's catalog links 1,804 cleaned signs to the raw take they came from. We compared 399 such pairs on
Bruce's skeleton (time-aligned with dynamic time warping):

- **Fingers.** Raw fingers are shakier than cleaned (finger jerk 1.37 vs 1.02 degrees/frame squared, median).
  A light Gaussian smoothing (sigma 1 frame at 30 fps) brings it to 1.25, about the same as the WLASL clips
  after their heavier video clean-up (1.22), while keeping real finger shapes. No take failed the 90-degree
  finger-jump gate.
- **Body turn.** Raw takes keep the signer's heading and lean in the capture room: the torso is turned about 10
  degrees on average (cleaned signs: 0.5), so two-hand chest signs (HAVE, LIKE) landed on one shoulder. Each take
  is now turned so the torso faces front on average (`face_front`); its movement around that stays. This alone cut
  the hand-position error against the cleaned versions by 16% (right hand) and 19% (left).
- **Arms.** After that, raw hands still sit a little lower (the forearm is less bent). A fixed swing of the upper
  arm and forearm (no twist; right 7 and 3 degrees, left 12 and 3), fitted on 279 pairs and checked on the other
  120, brings the total to -20% (right) and -27% (left). Applied everywhere, a lift pushed face signs into the
  face (THANK covered the eyes), so it fades out between chest and shoulder height.
- **Handedness.** Kept as recorded, as for the cleaned archive: about 4% of takes in both are left-handed.
  Mirroring them to the right hand was tried and broke face contacts (DEAF no longer touched the ear).

What the comparison also showed: most of the gap between raw and cleaned is per-sign hand editing, not a fixed
offset, so no automatic step will reach the cleaned quality.

## Results

- Words played first by each source: Studio Galt 1,947, raw takes 1,565, 3D-LEX 572, WLASL 145 (was 1,030).
- Top 1,000 English words with a commercial-use sign: 697 (was 308). Top 2,000: 1,242 (was 523).
- Raw core spans are short (median 1.1 s vs 2.1 s cleaned and 1.9 s WLASL), closer to signing speed.
- Before/after pictures: project files `reports/replace-wlasl-2026-12-12/`.

## Known problems

- Raw takes are not checked for meaning. Some are false starts or a less common form (HAVE uses one hand;
  one LOOK take is a hand at the forehead). Several plain takes per word are kept, so a bad one can
  be dropped from `picks.json` and the next plays. Deaf review should go through the most used words first.
- Some hands still sit low (TIME, NEED) and can fall below a tight picture-in-picture frame.
- DO has no glove take. TO, FROM, DURING, EACH and ~140 other words still play from WLASL.
