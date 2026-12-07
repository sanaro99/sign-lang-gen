// Smooth skin weights over the mesh surface to hide the stair-stepping left when the exporter cut each vertex to 4 joints.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
const [,, inp, out, itersArg] = process.argv; const ITERS = +(itersArg||3);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
const doc = await io.read(inp);
for(const mesh of doc.getRoot().listMeshes()){
  const name = mesh.getName();
  mesh.listPrimitives().forEach((prim, pi)=>{
    const want = /Outfits/.test(name) || (/BodyMesh/.test(name) && process.env.BODY);
    if(!want) return;
    const J = prim.getAttribute('JOINTS_0'), W = prim.getAttribute('WEIGHTS_0'), P = prim.getAttribute('POSITION'), I = prim.getIndices();
    if(!J || !W || !I) return;
    const n = P.getCount(), pe=[0,0,0], je=[0,0,0,0], we=[0,0,0,0];
    // weld duplicates (UV seams) by position so smoothing crosses seams
    const key = new Map(), grp = new Int32Array(n);
    for(let i=0;i<n;i++){ P.getElement(i,pe); const k = pe.map(v=>Math.round(v*1e5)).join(','); if(!key.has(k)) key.set(k, key.size); grp[i]=key.get(k); }
    const G = key.size, nb = Array.from({length:G}, ()=>new Set());
    const idx = I.getArray();
    for(let t=0;t<idx.length;t+=3){ const a=grp[idx[t]], b=grp[idx[t+1]], c=grp[idx[t+2]]; nb[a].add(b).add(c); nb[b].add(a).add(c); nb[c].add(a).add(b); }
    // per-group weights (from the first vertex of each group)
    let cur = Array.from({length:G}, ()=>null);
    for(let i=0;i<n;i++){ const g=grp[i]; if(cur[g]) continue; J.getElement(i,je); W.getElement(i,we); const m=new Map(); for(let k=0;k<4;k++) if(we[k]>0) m.set(je[k], (m.get(je[k])||0)+we[k]); cur[g]=m; }
    const IT = /BodyMesh/.test(name) ? +(process.env.BODY||0) : ITERS;
    for(let it=0; it<IT; it++){
      const next = new Array(G);
      for(let g=0; g<G; g++){
        const m = new Map(); for(const [j,w] of cur[g]) m.set(j, w*0.5);
        const ns = nb[g]; const f = ns.size ? 0.5/ns.size : 0;
        if(!ns.size) for(const [j,w] of cur[g]) m.set(j, w);
        for(const h of ns) for(const [j,w] of cur[h]) m.set(j, (m.get(j)||0) + w*f);
        next[g] = m;
      }
      cur = next;
    }
    for(let i=0;i<n;i++){
      const top = [...cur[grp[i]].entries()].sort((a,b)=>b[1]-a[1]).slice(0,4); const s = top.reduce((a,x)=>a+x[1],0);
      for(let k=0;k<4;k++){ je[k] = top[k] ? top[k][0] : 0; we[k] = top[k] ? top[k][1]/s : 0; }
      J.setElement(i, je); W.setElement(i, we);
    }
    console.log('smoothed', name, pi, n, 'verts', G, 'welded');
  });
}
await io.write(out, doc);
