// Checks the built packages (spec asl-interpreter-avatar, Requirements 8.4, 12 and 14.2).
import {readFile, stat} from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
const root=path.resolve(import.meta.dirname,'..');
for(const flavor of ['demo','dev']){
 const dir=path.join(root,'dist',flavor);
 const m=JSON.parse(await readFile(path.join(dir,'manifest.json'),'utf8'));
 assert.deepEqual(m.permissions,['storage'],'Only the storage permission');
 assert.equal(m.host_permissions.length,1);
 assert.match(m.host_permissions[0],/^http:\/\/127\.0\.0\.1:\d+\/\*$/,'Only the loopback service');
 assert.deepEqual(m.content_scripts[0].matches,['https://www.youtube.com/*']);
 // The caption reader runs in YouTube's page (it reads the player's own caption responses), on YouTube only.
 assert.deepEqual(m.content_scripts[1],{matches:['https://www.youtube.com/*'],js:['captions.js'],run_at:'document_start',world:'MAIN'});
 assert.equal(m.content_scripts.length,2);
 assert.deepEqual(m.web_accessible_resources,[{resources:['avatar/*','capture-worklet.js'],matches:['https://www.youtube.com/*']}],'Only the avatar and the audio worklet are web-accessible, only to YouTube');
 assert.equal(m.content_security_policy.extension_pages,"script-src 'self' 'wasm-unsafe-eval'; object-src 'self'");
 for(const name of ['content.js','sw.js','captions.js','capture-worklet.js']){
  const code=await readFile(path.join(dir,name),'utf8');
  assert(code.length>(name==='capture-worklet.js'?300:2000),name+' is empty');
  assert(!/-----BEGIN .*PRIVATE KEY-----|sk-[A-Za-z0-9]{24,}/.test(code),'Possible credential in '+name);
  if(flavor==='demo')assert(!/class PlaceholderRenderer|STUB_GLOSS|measurementHarness/.test(code),'Development code in demo');
 }
 // The avatar: CSP-safe page, bundled three.js, model and textures present, nothing loaded remotely.
 const html=await readFile(path.join(dir,'avatar/avatar.html'),'utf8');
 assert(!/<script(?![^>]*\bsrc=)[^>]*>/.test(html),'Inline script in avatar.html');
 assert(!/<script[^>]+src=["']https?:/.test(html)&&!/<link[^>]+href=["']https?:/.test(html),'Remote resource in avatar.html');
 const js=await readFile(path.join(dir,'avatar/avatar.js'),'utf8');
 assert(!/https:\/\/cdn\.jsdelivr\.net|from\s*["']https?:/.test(js),'Remote import in avatar.js');
 assert(/gensl\.play/.test(js),'avatar.js lacks the control interface');
 // The one shared avatar player (gensl/avatar.html), with the latest motion work: natural-motion clean-up
 // (NATURAL-MOTION.md), the see-through embed and the character-bounds messages the overlay needs.
 assert(/nonatural/.test(js),'avatar.js is not the current shared player (no natural-motion code)');
 assert(/gensl\.bounds/.test(js),'avatar.js does not report where the character is (gensl.bounds)');
 assert(/bg=none|'bg'/.test(js)||/get\(["']bg["']\)/.test(js),'avatar.js lacks the see-through embed option');
 assert((await stat(path.join(dir,'avatar/bruce.glb'))).size>10e6,'bruce.glb missing');
 for(const t of ['Hair_S_Casual_CardsAtlas_Attribute_a.png','Eyebrows_M_FlatThick_CardsAtlas_Attribute_a.png'])
  await stat(path.join(dir,'avatar/textures',t));
}
console.log('PASS: both packages: minimal permissions, only the avatar and audio worklet web-accessible, CSP-safe bundled avatar, no credentials or dev code in demo');
