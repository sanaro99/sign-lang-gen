// Studio Galt "Mixamo TPose.fbx" -> the same pose JSON their release pack ships ("SLMA ... JSON poses"), so
// build_motion_library.py can read signs that are newer than the last pack, or only in the FBX packs.
//
//   node fbx_to_pose_json.mjs <in.fbx> <out.json> [fps]
//
// Uses three.js FBXLoader (three is a dev dependency of ../../extension). Bone names are restored to
// "mixamorig:Name"; rest is the file's own pose (the T-pose), quats are local rotations per frame.
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { basename } from 'node:path';
import { pathToFileURL } from 'node:url';

// FBX files that reference textures make three's loader create <img> elements; there is no DOM here and the
// textures are not needed, so give it inert stand-ins.
globalThis.document ??= { createElementNS: () => ({ style: {}, addEventListener() {}, removeEventListener() {}, setAttribute() {} }) };
globalThis.self ??= globalThis;
const require = createRequire(new URL('../../extension/package.json', import.meta.url));
const threeDir = require.resolve('three').replace(/build[\\/]three\.cjs$|build[\\/]three\.module\.js$/, '');
const THREE = await import(pathToFileURL(threeDir + 'build/three.module.js'));
const { FBXLoader } = await import(pathToFileURL(threeDir + 'examples/jsm/loaders/FBXLoader.js'));

const [inPath, outPath, fpsArg] = process.argv.slice(2);
const fps = Number(fpsArg || 30);
const buf = readFileSync(inPath);
const root = new FBXLoader().parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), '');

// Skeletons: Mixamo ("mixamorig:Hips"), UE5 Manny ("pelvis", spine_01..05) or the old UE4 mannequin
// (spine_01..03). Mannequin bones are renamed to the Mixamo names the builder reads; bones it does not read
// (metacarpals, twist bones, spine_02/04) keep their own names and still take part in the bone chain.
const all = [];
root.traverse(o => { if (o.isBone) all.push(o); });
const has = n => all.some(b => b.name === n);
const MANNY = { pelvis: 'Hips', neck_01: 'Neck', head: 'Head',
  ...(has('spine_05') ? { spine_01: 'Spine', spine_03: 'Spine1', spine_05: 'Spine2' } : { spine_01: 'Spine', spine_02: 'Spine1', spine_03: 'Spine2' }) };
for (const [s, side] of [['l', 'Left'], ['r', 'Right']]) {
  Object.assign(MANNY, { [`clavicle_${s}`]: `${side}Shoulder`, [`upperarm_${s}`]: `${side}Arm`,
    [`lowerarm_${s}`]: `${side}ForeArm`, [`hand_${s}`]: `${side}Hand` });
  for (const f of ['thumb', 'index', 'middle', 'ring', 'pinky'])
    for (const k of [1, 2, 3]) MANNY[`${f}_0${k}_${s}`] = `${side}Hand${f[0].toUpperCase() + f.slice(1)}${k}`;
}
// Mixamo names, with the "mixamorig:" prefix or (3D-LEX, Ready Player Me) without it.
const mixamo = all.some(b => /^mixamorig/.test(b.name)) || has('Hips') && has('LeftHandIndex1');
const name = b => (mixamo ? 'mixamorig:' + b.name.replace(/^mixamorig:?/, '') : MANNY[b.name] ? 'mixamorig:' + MANNY[b.name] : b.name);
const hipsBone = all.find(b => name(b) === 'mixamorig:Hips');
if (!hipsBone) throw new Error('no hips/pelvis bone in ' + inPath);
const bones = [];
hipsBone.traverse(o => { if (o.isBone && !/^ik_|_twist_|^VB /.test(o.name)) bones.push(o); });
const index = new Map(bones.map((b, i) => [b, i]));
const parents = bones.map(b => (index.has(b.parent) ? index.get(b.parent) : -1));
const r = (x, k = 5) => Number(x.toFixed(k));
// Whatever sits above the hips (an armature node, Manny's root bone) carries the file's axis and unit
// conversion: fold it into the hips, as the pack's exporter does.
const above = () => { hipsBone.parent?.updateWorldMatrix(true, false); return hipsBone.parent ? hipsBone.parent.matrixWorld.clone() : new THREE.Matrix4(); };
const m = new THREE.Matrix4(), p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
const folded = (A) => { m.compose(hipsBone.position, hipsBone.quaternion, new THREE.Vector3(1, 1, 1)).premultiply(A).decompose(p, q, s); return [p.toArray(), q.toArray()]; };
const rest = {};
for (const b of bones) rest[name(b)] = { t: b.position.toArray().map(x => r(x)), q: b.quaternion.toArray().map(x => r(x)) };
{ const [t, qq] = folded(above()); rest['mixamorig:Hips'] = { t: t.map(x => r(x)), q: qq.map(x => r(x)) }; }

const clip = root.animations[0];
if (!clip) throw new Error('no animation in ' + inPath);
// Some exporters (3D-LEX, via Unreal) keep the recording's timecode, so keys start hours in. Start at zero.
const t0 = Math.min(...clip.tracks.map(t => t.times[0]));
if (t0 > 0) { for (const t of clip.tracks) t.shift(-t0); clip.resetDuration(); }
const mixer = new THREE.AnimationMixer(root);
mixer.clipAction(clip).play();
const frames = Math.round(clip.duration * fps) + 1;
const quats = Object.fromEntries(bones.map(b => [name(b), []]));
const hips = [];
for (let f = 0; f < frames; f++) {
  mixer.setTime(Math.min(f / fps, clip.duration));
  for (const b of bones) if (b !== hipsBone) quats[name(b)].push(...b.quaternion.toArray().map(x => r(x, 4)));
  const [t, qq] = folded(above());
  hips.push(...t.map(x => r(x, 4)));
  quats['mixamorig:Hips'].push(...qq.map(x => r(x, 4)));
}

const id = basename(inPath).replace(/(\s+(No Mesh Mixamo|Mixamo TPose|Manny TPose|No Mesh UE Mannequin))?\.fbx$/i, '');
writeFileSync(outPath, JSON.stringify({ id, skeleton: 'mixamo', yup: true, fps, frames, duration: r((frames - 1) / fps, 4),
  bones: bones.map(name), parents, rest, hips_pos: hips, quats }));
console.log(`${id}: ${bones.length} bones, ${frames} frames`);
