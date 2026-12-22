// Writes pipeline/service/signsources/bruce_rest.json: where Bruce's joints are in his rest pose, and how far
// forward his jacket and face reach at a few places. The sign builder (signsources/described.py) needs both, and
// bruce.glb is compressed, so the numbers are read from the running page. Run again only if bruce.glb changes:
//   python -m http.server 8123            (in gensl/)
//   node tools/bruce_rest.mjs http://127.0.0.1:8123/avatar.html
// Needs the extension's packages (pipeline/extension, npm install).
import fs from 'node:fs'; import {createRequire} from 'node:module';
const {chromium} = createRequire(new URL('../pipeline/extension/package.json', import.meta.url))('playwright');
const HANDS = ['l', 'r'].flatMap(s => ['hand', ...['thumb', 'index', 'middle', 'ring', 'pinky'].flatMap(f => [1, 2, 3].map(k => `${f}_0${k}`))].map(n => `${n}_${s}`));
const JOINTS = ['pelvis', 'spine_01', 'spine_03', 'spine_05', 'neck_01', 'head', ...['l', 'r'].flatMap(s => ['clavicle', 'upperarm', 'lowerarm'].map(n => `${n}_${s}`)), ...HANDS];
const b = await chromium.launch(), p = await b.newPage();
await p.goto((process.argv[2] || 'http://127.0.0.1:8123/avatar.html') + '?embed=1');
await p.waitForFunction(() => window._ready, null, {timeout: 120000});
const got = await p.evaluate(JOINTS => {
  const cam = window._cam(); let top = cam.b('Head'); while(top.parent) top = top.parent;
  const joints = {}, pts = [];
  top.updateMatrixWorld(true);
  top.traverse(o => { const n = o.name.replace(/_[12]$/, ''); if(o.isBone && o.userData.restP && JOINTS.includes(n)) joints[n] = o.userData.restP.toArray(); });
  top.traverse(o => { if(!o.isSkinnedMesh || !/Jacket|Head_Baked|Face|Skin/i.test(o.material.name + ' ' + o.name) || !o.visible) return;
    const P = o.geometry.attributes.position, I = o.geometry.attributes.skinIndex, W = o.geometry.attributes.skinWeight, v = o.position.clone();
    for(let i = 0; i < P.count; i++){ let arm = 0; for(let k = 0; k < 4; k++) if(/arm|hand|thumb|index|middle|ring|pinky/.test(o.skeleton.bones[I.getComponent(i, k)].name)) arm += W.getComponent(i, k); if(arm > .5) continue;
      o.getVertexPosition(i, v); v.applyMatrix4(o.matrixWorld); pts.push([v.x, v.y, v.z]); } });
  return {joints, pts};
}, JOINTS);
await b.close();
const J = got.joints, miss = JOINTS.filter(n => !J[n]); if(miss.length) throw new Error('joints not found: ' + miss);
const r = x => Math.round(x*1e4)/1e4, sh = (J.upperarm_l[1] + J.upperarm_r[1])/2, hip = J.pelvis[1], head = J.head[1], cx = J.neck_01[0], half = (J.upperarm_l[0] - J.upperarm_r[0])/2;
// name: height, and distance from the middle toward the hand's own side
const PLACES = {chin: [head + .02, 0], neck: [(sh + head)/2 + .01, 0], 'upper chest': [sh - .06, .5*half], chest: [sh - .17, .5*half], 'middle of the chest': [sh - .17, 0], belly: [hip + .12, 0], shoulder: [sh, half], side: [sh - .17, half + .06]};
const front = (x, y) => { let z = -1; for(const q of got.pts) if(Math.hypot(q[0] - x, q[1] - y) < .02) z = Math.max(z, q[2]); return z; };
const places = Object.fromEntries(Object.entries(PLACES).map(([n, [y, x]]) => { let z = front(cx + x, y); if(z < -.5) z = front(cx + .5*half, y); return [n, [r(x), r(y), r(z)]]; }));
const out = new URL('../pipeline/service/signsources/bruce_rest.json', import.meta.url);
fs.writeFileSync(out, JSON.stringify({about: 'Bruce at rest, metres, +Y up, facing +Z, +X his left. Made by gensl/tools/bruce_rest.mjs. places: [toward the hand\'s own side, height, front surface].',
  joints: Object.fromEntries(JOINTS.map(n => [n, J[n].map(r)])), places}, null, 1).replace(/\[\s+([^\]]*?)\s+\]/g, (m, a) => '[' + a.replace(/\s+/g, ' ') + ']') + '\n');
console.log(JOINTS.length, 'joints', places, got.pts.length);
