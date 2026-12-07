import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { compactPrimitive, prune } from '@gltf-transform/functions';
const [,, inp, out, cutArg] = process.argv; const CUT = +(cutArg||0.82);
const doc = await new NodeIO().registerExtensions(ALL_EXTENSIONS).read(inp);
for(const n of doc.getRoot().listNodes()){ if(/^Beard_/.test(n.getName()) || /^Beard_/.test(n.getMesh()?.getName()||'')){ n.getMesh()?.dispose(); n.dispose(); console.log('removed beard'); } }
for(const m of doc.getRoot().listMeshes()) for(const p of m.listPrimitives()){
  const mat = p.getMaterial()?.getName()||'';
  if(/Face_Skin/.test(mat) && process.env.NECK){
    // hide the chest and shoulders of the head mesh: they sit under the jacket and poke through when the arm lifts
    const NECK = +process.env.NECK, P = p.getAttribute('POSITION'), I = p.getIndices(), a = I.getArray(), keep = [], e=[0,0,0];
    const SH = +(process.env.SHOULDER||0);
    for(let t=0;t<a.length;t+=3){ let hi=false; for(let k=0;k<3;k++){ P.getElement(a[t+k],e); const r = Math.hypot(e[0], e[2]+0.02); if(e[1]>=NECK && !(SH && e[1] < SH && r > 0.075)) hi=true; } if(hi) keep.push(a[t],a[t+1],a[t+2]); }
    I.setArray(new Uint32Array(keep)); console.log('face tris', a.length/3, '->', keep.length/3); continue;
  }
  if(/Shoes/.test(mat)){ p.dispose(); console.log('removed shoes'); continue; }
  if(/Pants/.test(mat)){
    const P = p.getAttribute('POSITION'), I = p.getIndices(), a = I.getArray(), keep = [], e=[0,0,0];
    for(let t=0;t<a.length;t+=3){ let hi=false; for(let k=0;k<3;k++){ P.getElement(a[t+k],e); if(e[1]>=CUT) hi=true; } if(hi) keep.push(a[t],a[t+1],a[t+2]); }
    I.setArray(new Uint32Array(keep)); compactPrimitive(p); console.log('pants tris', a.length/3, '->', keep.length/3);
  }
}
if(process.env.WHITE){ for(const m of doc.getRoot().listMaterials()) if(/Jacket/.test(m.getName())){ m.setBaseColorTexture(null); m.setBaseColorFactor([0.78,0.78,0.76,1]); console.log('jacket white'); } }
await doc.transform(prune());
await new NodeIO().registerExtensions(ALL_EXTENSIONS).write(out, doc);
