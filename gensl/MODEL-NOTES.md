# Avatar model notes: the technical details

The plain-language overview is in the [README](README.md). This page is for people who edit the 3D model or the
page that draws it. File names below are relative to this folder.

## What this is

`bruce.glb` is a realistic 3D person for testing GenSL's signing avatar in a web browser. It is the
MetaHuman character "Bruce", made with Epic's MetaHuman Creator and converted to glTF by the open-source
project github.com/creategamecharacters/metahuman-to-glb. We then cleaned it up for signing:

- upper body only (legs and shoes removed), no beard, plain white jacket
- jacket skin weights smoothed so the sleeves and shoulders don't tear when the arms move
- lightly compressed (meshopt): 24.7 MB, and it looks the same as the 85 MB original

It is the model behind the live demo (https://claude.ai/artifact/7JQo6RpuQnpMsBPF9oMDYb). That page's code
is `avatar.html` in this folder.

**Licence: commercial use is allowed.** Two sets of terms apply, and both permit it:

- The converter's code is under the MIT licence, which allows commercial use.
- The character is a MetaHuman, so Epic's MetaHuman licence also applies. Since June 2025 MetaHumans can be used
  in any engine or software, including web pages like ours, and in commercial products. They are free for anyone
  with under $1 million a year in revenue. Above that, Unreal Engine seat licences are needed. The one firm rule
  is: don't use MetaHumans to train or improve AI models. Using them in a product that has AI in it is fine.

So GenSL can use Bruce beyond research, in the product too. Check Epic's licence page again before launch,
because its terms can change: https://www.metahuman.com/license

## What's in this folder

| File | What it is |
|---|---|
| `bruce.glb` | The model: body, face, clothes, three skeletons, 51 face shapes |
| `textures/` | Cut-out (alpha) textures for the hair, eyebrows, mustache and eyelashes. The page loads them separately |
| `example.html` | A small working page: loads Bruce, has sliders for eyebrows, jaw and head turn |
| `avatar.html` | The full signing avatar (signs, face markers, mouth shapes) with a control interface for other programs |
| `DRIVING.md` | **How a program (e.g. the YouTube extension) drives the avatar**, with a content-script sketch |
| `driver-example.html`, `sample-captions.json` | Working example: a caption timeline in the translator's output format driving the avatar |
| `pipeline/` | **The whole speech-to-sign pipeline**: local service (speech to text, gloss, SignIR check, signing plan, recorded motion) and the YouTube extension that shows Bruce. See `pipeline/README.md` |
| `tools/smooth.mjs`, `tools/trim.mjs` | The scripts that made this file from the converter's output (see "Rebuilding") |

## Quick start

From this folder:

```
python3 -m http.server 8000
```

Then open http://localhost:8000/example.html (the simple version), http://localhost:8000/avatar.html (the full
avatar) or http://localhost:8000/driver-example.html (a program driving it, see DRIVING.md). Opening the file straight from disk won't work, because browsers
block loading the model that way.

## What the model contains

- **Face:** 51 face shapes with Apple ARKit names, such as `browInnerUp`, `jawOpen`, `mouthPucker`, `cheekPuff`
  and `tongueOut`. In the file they are named like `AK_17_JawOpen`. Remove the `AK_NN_` prefix and make the
  first letter lower case to get the ARKit name. This means face-tracking data in ARKit format can drive the
  face directly.
- **Hands:** 15 finger joints per hand, plus MetaHuman's extra knuckle and palm helper joints.
- **Body joints:** Unreal-style names (`spine_05`, `neck_01`, `head`, `clavicle_r`, `upperarm_r`, `lowerarm_r`,
  `hand_r`, `index_01_r`...). Copies of these joints end in `_1` or `_2`.
- The file's starting pose is relaxed, not a T-pose: the arms hang about 52 degrees below straight out, with the elbows
  bent about 37 degrees. Joint angles read from it are relative to that.

## Five things to know before using it (all shown in example.html)

1. **Load it with the meshopt decoder.** In Three.js:
   `loader.setMeshoptDecoder(MeshoptDecoder)`.
2. **Three skeletons.** The face, body and clothes each have their own copy of the skeleton. Move only the
   body skeleton (the one used by `SKM_Bruce_BodyMesh`), then copy each joint's position, rotation and scale
   to the matching joints of the other two skeletons every frame.
3. **Bind pose fix.** Compression stores a scale inside the bind matrices, so the joints' resting positions in
   the file don't match the skin. At load, rebuild each joint from its bind matrix, corrected with the pelvis:
   `Q = pelvis.matrixWorld × boneInverse(pelvis)`, then `jointWorld = Q × inverse(boneInverse(joint))`.
4. **Hair, brows and mustache are flat "cards"**, not skinned. Give them their alpha texture from `textures/`,
   turn depth writing on, attach them to the `head` joint (after step 3) so they follow the head, and add a
   second soft see-through pass so the hair looks full rather than stringy.
5. **Hide the `M_Hide` material.** It's a placeholder part that should stay invisible.

## Doing more (the full demo has these)

The full avatar page (`avatar.html`) also handles:

- **Skin and sleeves that bend like an arm:** much of the skin and cloth hangs on about 100 small helper joints. In Unreal,
  extra rules move them; those rules are not in the exported file, so here they stay still and dent the fingers, sleeves and
  shoulders. At load the page gives their share back to the main joints and evens it out (`tidyWeights`). Each frame it also
  spreads the turn of the arm along the sleeve and bends elbow and wrist half-way through a joint in between
  (`driveArmSkin`). See `pipeline/NATURAL-MOTION.md`, "Fingers, wrists and sleeves".
- **Handshapes:** finger curls, with separate thumb positions for each handshape.
- **Signs and sentences:** arm reaching, keeping hands out of the face and body, and smooth moves between signs.
  The wrist turn is blended separately from the wrist bend, so it never turns the impossible way round.
- **Face markers and mouth shapes:** grammar faces (yes/no question, negation...), ASL mouth shapes (MM, OO,
  CHA, TH, CS, puffed cheeks, PAH) and light English mouthing.
- **Eyebrow hair that moves with the brows** (`followFace`), and skin under the jacket hidden in the shader.

## Rebuilding the file

The steps, using glTF-Transform 4.5 in Node (first run `npm install @gltf-transform/core@4.5 @gltf-transform/extensions@4.5 @gltf-transform/functions@4.5 @gltf-transform/cli@4.5 meshoptimizer` in the tools folder):

1. Get `bruce.glb` from the converter's repository.
2. `BODY=2 node tools/smooth.mjs in.glb smoothed.glb 10` smooths the skin weights (10 passes on the jacket, 2 on the body;
   20 passes made the upper arms look thin).
3. `WHITE=1 NECK=1.63 node tools/trim.mjs smoothed.glb trimmed.glb` removes the beard, the shoes and the legs
   below the hands. It also removes the neck skin under the collar and drops the jacket colour texture, which
   gives the plain white jacket.
4. `npx gltf-transform meshopt trimmed.glb bruce.glb --level high --quantize-position 16 --quantize-normal 12
   --quantize-texcoord 16`

## Known limits

- Don't use the model to train or improve AI models (Epic's rule). If GenSL passes $1M a year in revenue, budget for Unreal seat licences.
- The jacket has two layers on the upper arm, so an edge like a short sleeve shows there. Small dark flecks on that layer and
  a thin dark line at the hem are in the model file.
- The face has no shape that fully closes the lips, so OO-type shapes leave a small gap.
- In `example.html`, `jawOpen` alone also brings the tongue forward. The demo adds lip shapes to make the
  mouth look more natural.
