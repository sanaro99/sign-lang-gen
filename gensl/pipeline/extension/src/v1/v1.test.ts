import { describe, expect, it, vi } from 'vitest';
import { ChunkAssembler, CHUNK_SAMPLES, Downsampler, toBase64 } from './chunker';
import { affectFace, avatarGloss, motionGaps, nmmFromPlan, toAvatarItem, unknownSigns } from './avatarItem';
import { MAX_WAITING, RehearsalTimeline, settleWithin, SignQueue } from './signQueue';
import { AVATAR_RECIPIENT, buildAudioDisclosure, canonical, InfoError, recipientsFromInfo } from './audioConsent';
import { createV1Router, decodeV1, validMotion, validPlans } from './router';
import type { MotionHandoff, ServicePlan } from './protocol';

const sid='11111111-2222-4333-8444-555555555555';
const vkey='a'.repeat(32);

function plan(o:Partial<ServicePlan>&{glosses?:string[];grammar?:string[]}={}):ServicePlan{
 const g=o.glosses??['HELLO','IX-1p','DEAF'];
 return {seq:o.seq??1,utteranceId:o.utteranceId??'u1',outcome:o.outcome??'ok',english:'Hello, I am Deaf.',gloss:g.join(' '),
  videoStartMs:o.videoStartMs??1000,videoEndMs:o.videoEndMs??3000,
  delivery:o.delivery??{voiceLevel:'normal',effort:0,rateRatio:1,arousal:0,valence:0,contour:'level',emphasised:[],hesitations:0,pauses:0},
  plan:{signs:g.map((s,i)=>({gloss:s,tokenIndex:i,startMs:i*500,durationMs:450,holdMs:0,size:1,tempo:1,tension:.5,mouth:null,cues:['gloss:'+s]})),
   grammar:(o.grammar??[]).map(t=>({type:t,startMs:0,endMs:1500,intensity:1,cues:[]})),endMs:1600,omitted:[],
   kinematics:{size:1,tempo:1,tension:.5},roleShift:null}};
}

describe('audio chunking', () => {
 it('downsamples 48 kHz to 16 kHz with the right length and level', () => {
  const d=new Downsampler(48000);
  const tone=new Float32Array(48000).map((_,i)=>0.5*Math.sin(2*Math.PI*200*i/48000));
  let n=0,peak=0;
  for(let i=0;i<tone.length;i+=4096){const out=d.push(tone.subarray(i,i+4096));n+=out.length;for(const v of out)peak=Math.max(peak,Math.abs(v));}
  expect(Math.abs(n-16000)).toBeLessThanOrEqual(2);
  expect(peak/32767).toBeGreaterThan(0.45);
  expect(peak/32767).toBeLessThan(0.51);
 });
 it('rejects input slower than 16 kHz', () => {expect(()=>new Downsampler(8000)).toThrow();});
 it('emits 250 ms chunks whose video times are continuous and follow the playback rate', () => {
  const a=new ChunkAssembler();
  const out=[];let video=10_000;
  for(let i=0;i<10;i++){video+=1365/16*2;out.push(...a.push(new Int16Array(1365),video,2));}  // 2x playback
  expect(out.length).toBe(Math.floor(13650/CHUNK_SAMPLES));
  for(const c of out)expect(c.videoEndMs-c.videoStartMs).toBeCloseTo(500,0);   // 250 ms of audio = 500 ms of video
  for(let i=1;i<out.length;i++)expect(Math.abs(out[i]!.videoStartMs-out[i-1]!.videoEndMs)).toBeLessThan(1);
  expect(out.map(c=>c.seq)).toEqual(out.map((_,i)=>i));
  expect(atob(out[0]!.pcm16).length).toBe(CHUNK_SAMPLES*2);
 });
 it('encodes little-endian Int16', () => {
  expect([...atob(toBase64(Int16Array.from([1,-2])))].map(c=>c.charCodeAt(0))).toEqual([1,0,254,255]);
 });
});

describe('plan to avatar item', () => {
 it('maps our gloss to the avatar sign names and lists unknown signs', () => {
  const item=toAvatarItem(plan())!;
  expect(item.gloss).toEqual(['HELLO','ME','DEAF']);
  expect(unknownSigns(toAvatarItem(plan({glosses:['IX-2p','STORE']}))!,['YOU','ME'])).toEqual(['STORE']);
  expect(avatarGloss('ix-1p')).toBe('ME');
 });
 it('passes the grammar track as the four face markers', () => {
  expect(nmmFromPlan(plan({grammar:['yn_question','negation']}))).toEqual({yes_no_question:true,wh_question:false,conditional:false,negation:true});
 });
 it('lets emotion choose the face only when no grammar marker applies', () => {
  const happy={voiceLevel:'normal',effort:0,rateRatio:1,arousal:.3,valence:.8,contour:'level',emphasised:[],hesitations:0,pauses:0};
  expect(toAvatarItem(plan({delivery:happy}))!.face).toBe('Happy');
  const q=plan({delivery:happy,grammar:['yn_question']});
  expect(affectFace(q,nmmFromPlan(q))).toBeUndefined();
 });
 it('carries the planned duration and mouth shape, and keeps hands up when more is queued', () => {
  const p=plan();p.plan!.signs[1]!.mouth='CHA';
  const item=toAvatarItem(p,{moreQueued:true})!;
  expect(item.duration).toBeCloseTo(1.6);
  expect(item.mouth).toBe('CHA');
  expect(item.rest).toBe(false);
 });
 it('returns nothing for a plan without signs', () => {expect(toAvatarItem({...plan(),plan:undefined})).toBeNull();});
});

describe('consecutive-interpreter queue', () => {
 it('signs one sentence at a time, in arrival order', () => {
  const q=new SignQueue();
  q.offer(plan({utteranceId:'a'}));q.offer(plan({utteranceId:'b'}));
  expect(q.next()?.plan.utteranceId).toBe('a');
  expect(q.next()).toBeNull();                       // busy
  q.done();
  expect(q.next()?.plan.utteranceId).toBe('b');
 });
 it('drops the oldest waiting sentences when it falls behind', () => {
  const q=new SignQueue();
  q.offer(plan({utteranceId:'a'}));q.next();       // a is playing
  for(const u of ['b','c','d','e'])q.offer(plan({utteranceId:u}));
  expect(q.waitingCount).toBe(MAX_WAITING);
  expect(q.counters.droppedBehind).toBe(2);
  q.done();expect(q.next()?.plan.utteranceId).toBe('d');
 });
 it('ignores duplicates and plans that have nothing to sign', () => {
  const q=new SignQueue();
  expect(q.offer(plan())).toBe(true);
  expect(q.offer(plan())).toBe(false);
  expect(q.offer(plan({utteranceId:'x',outcome:'failed'}))).toBe(false);
  expect(q.counters.empty).toBe(1);
 });
 it('clear() forgets waiting sentences on seek', () => {
  const q=new SignQueue();q.offer(plan());q.clear();expect(q.next()).toBeNull();
 });
});

describe('waiting for the avatar to finish a sentence', () => {
 it('passes the avatar\'s answer through', async () => {
  await expect(settleWithin(Promise.resolve('done'),1000,()=>true)).resolves.toBe('done');
 });
 it('gives up when the avatar never answers, so the queue is not stuck busy', async () => {
  vi.useFakeTimers();
  try{
   const q=new SignQueue();q.offer(plan({utteranceId:'a'}));q.offer(plan({utteranceId:'b'}));
   q.next();                                        // a is playing; the avatar never answers
   let settled:unknown='pending';
   void settleWithin(new Promise<never>(()=>{}),2000,()=>true).then(v=>{settled=v;q.done();});
   await vi.advanceTimersByTimeAsync(1500);expect(settled).toBe('pending');
   await vi.advanceTimersByTimeAsync(1000);expect(settled).toBeNull();
   expect(q.next()?.plan.utteranceId).toBe('b');     // the next sentence is signed
  }finally{vi.useRealTimers();}
 });
 it('does not count time while the video is paused', async () => {
  vi.useFakeTimers();
  try{
   let playing=false,settled:unknown='pending';
   void settleWithin(new Promise<never>(()=>{}),1000,()=>playing).then(v=>{settled=v;});
   await vi.advanceTimersByTimeAsync(60_000);expect(settled).toBe('pending');
   playing=true;await vi.advanceTimersByTimeAsync(1000);expect(settled).toBeNull();
  }finally{vi.useRealTimers();}
 });
});

describe('rehearsal timeline', () => {
 it('releases plans at their speech time and skips stale ones after a seek', () => {
  const t=new RehearsalTimeline([plan({utteranceId:'a',videoStartMs:1000,videoEndMs:2000}),plan({utteranceId:'b',videoStartMs:5000,videoEndMs:6000})]);
  expect(t.due(500).due).toEqual([]);
  expect(t.due(1100).due.map(p=>p.utteranceId)).toEqual(['a']);
  t.seek(0);
  const late=t.due(9000);
  expect(late.due).toEqual([]);
  expect(late.stale).toBe(2);
 });
});

describe('audio consent', () => {
 const info={contractVersion:'1',mode:'live',recipients:[
  {role:'generation_service',name:'Local service',declaredLocation:'this_device',receives:['video_audio']},
  {role:'model_provider',name:'Ollama',origin:'http://127.0.0.1:11434',model:'gemma4:e4b',declaredLocation:'this_device',receives:['recognised_text']}]};
 it('builds an on-device disclosure that names every recipient, including the avatar', async () => {
  const d=await buildAudioDisclosure(recipientsFromInfo(info,'http://127.0.0.1:8787'));
  expect(d.allOnDevice).toBe(true);
  expect(d.summary).toMatch(/processed on this computer/);
  expect(d.lines).toHaveLength(3);
  expect(d.lines.join('\n')).toMatch(/audio of the current video/);
  expect(d.fingerprint).toMatch(/^[0-9a-f]{64}$/);
 });
 it('changes the fingerprint when a recipient or its location changes', async () => {
  const base=await buildAudioDisclosure(recipientsFromInfo(info,'http://127.0.0.1:8787'));
  const remote=structuredClone(info);remote.recipients[1]!.declaredLocation='remote';
  const r=await buildAudioDisclosure(recipientsFromInfo(remote,'http://127.0.0.1:8787'));
  expect(r.fingerprint).not.toBe(base.fingerprint);
  expect(r.allOnDevice).toBe(false);
  const model=structuredClone(info);model.recipients[1]!.model='other';
  expect((await buildAudioDisclosure(recipientsFromInfo(model,'http://127.0.0.1:8787'))).fingerprint).not.toBe(base.fingerprint);
 });
 it('is independent of recipient order', () => {
  const a=recipientsFromInfo(info,'o'),b=[...a].reverse();
  expect(canonical([...a,AVATAR_RECIPIENT])).toBe(canonical([AVATAR_RECIPIENT,...b]));
 });
 it('rejects info that is not contract v1 or names unknown roles', () => {
  expect(()=>recipientsFromInfo({...info,contractVersion:'0'},'o')).toThrow(InfoError);
  expect(()=>recipientsFromInfo({...info,recipients:[{role:'spy',name:'x',declaredLocation:'remote'}]},'o')).toThrow(InfoError);
 });
});

describe('service-worker message validation', () => {
 const chunk={seq:0,videoStartMs:0,videoEndMs:250,sampleRate:16000,pcm16:'AAAA'};
 it('accepts well-formed requests', () => {
  expect(decodeV1({kind:'v1.audio',streamId:sid,chunk})?.kind).toBe('v1.audio');
  expect(decodeV1({kind:'v1.open',videoKey:vkey,keepRehearsal:false})?.kind).toBe('v1.open');
 });
 it('rejects extra fields, bad ids, raw video ids, oversized audio and bad times', () => {
  expect(decodeV1({kind:'v1.audio',streamId:sid,chunk,extra:1})).toBeNull();
  expect(decodeV1({kind:'v1.audio',streamId:'nope',chunk})).toBeNull();
  expect(decodeV1({kind:'v1.open',videoKey:'31y2Bq1RYQA',keepRehearsal:false})).toBeNull();
  expect(decodeV1({kind:'v1.audio',streamId:sid,chunk:{...chunk,pcm16:'A'.repeat(100_000)}})).toBeNull();
  expect(decodeV1({kind:'v1.audio',streamId:sid,chunk:{...chunk,videoEndMs:-1}})).toBeNull();
  expect(decodeV1({kind:'v1.audio',streamId:sid,chunk:{...chunk,sampleRate:44100}})).toBeNull();
  expect(decodeV1({kind:'unknown'})).toBeNull();
 });
 it('drops malformed plans from the service', () => {
  expect(validPlans([plan(),{seq:'x'},{...plan(),plan:{signs:'no'}}])).toHaveLength(1);
 });
});

describe('motion handoff slg-motion/1', () => {
 const bones=['spine_01','hand_r'];
 const q16=(frames:number)=>btoa('\0'.repeat(frames*bones.length*8));
 function handoff(o:Partial<MotionHandoff>={}):MotionHandoff{
  return {version:'slg-motion/1',label:'Experimental machine signing, pending Deaf ASL review',utteranceId:'u1',durationMs:1500,
   transcript:{text:'Please bring my book.',words:[]},gloss:'PLEASE BRING POSS-1p BOOK',signir:{status:'ok'},
   speaker:{id:'s0',referent:'R1',addressee:null},referents:[{id:'R1',label:'speaker 1',kind:'speaker',locus:{yawDeg:-25}}],
   ambiguous:[{word:'you',index:3,reason:'only one speaker heard so far'}],unsupported:[{gloss:'WAIT',kind:'missing',reason:'missing'}],
   coverage:{clip:1,fingerspell:1,procedural:0,missing:1},
   signs:[
    {gloss:'BRING',raw:'BRING',kind:'clip',clip:'c1',startMs:0,durationMs:600,holdMs:0,size:1,tension:.5,space:[0,0,0],aimYawDeg:-25,referents:[],notes:[],direction:null},
    {gloss:'TIM',raw:'fs-TIM',kind:'fingerspell',letters:['c2','c2'],startMs:700,durationMs:500,holdMs:0,size:1,tension:.5,space:[0,0,0],aimYawDeg:0,referents:[],notes:[],direction:null},
    {gloss:'WAIT',raw:'WAIT',kind:'missing',startMs:1300,durationMs:300,holdMs:0,size:1,tension:.5,space:[0,0,0],aimYawDeg:0,referents:[],notes:[],direction:null}],
   bones,clips:{c1:{key:'c1',frames:3,fps:30,bones:2,q16:q16(3)},c2:{key:'c2',frames:2,fps:30,bones:2,q16:q16(2)}},
   face:{stepMs:50,startMs:-100,channels:['browInnerUp'],frames:[[0],[0.5]]},...o};
 }
 it('accepts a well-formed handoff and keeps it on the plan', () => {
  expect(validMotion(handoff())).toBe(true);
  const [p]=validPlans([{...plan(),motion:handoff()}]);
  expect(p!.motion?.version).toBe('slg-motion/1');
 });
 it('removes a malformed handoff but still delivers the plan', () => {
  const bad=[{...handoff(),version:'slg-motion/2'},{...handoff(),clips:{c1:{key:'c1',frames:3,fps:30,bones:2,q16:q16(2)}}},
   handoff({signs:[{...handoff().signs[0]!,clip:'nope'}]}),handoff({bones:['x'.repeat(60)]}),
   {...handoff(),face:{stepMs:0,startMs:0,channels:[],frames:[]}}];
  for(const m of bad){
   expect(validMotion(m)).toBe(false);
   const out=validPlans([{...plan(),motion:m}]);
   expect(out).toHaveLength(1);
   expect(out[0]!.motion).toBeUndefined();
  }
 });
 it('lists the signs with no motion at all', () => {
  expect(motionGaps(handoff())).toEqual(['WAIT']);
 });
});

describe('service-worker router', () => {
 const info={contractVersion:'1',mode:'live',recipients:[{role:'generation_service',name:'Local service',declaredLocation:'this_device',receives:['video_audio']}]};
 async function setup(consent:'match'|'none'|'stale'){
  const calls:string[]=[];
  const fetcher=(async(url:string,init?:RequestInit)=>{
   calls.push((init?.method??'GET')+' '+url.replace('http://s',''));
   if(url.endsWith('/v1/info'))return new Response(JSON.stringify(info));
   if(url.endsWith('/v1/streams'))return new Response(JSON.stringify({streamId:sid}),{status:201});
   if(url.includes('/plans'))return new Response(JSON.stringify({plans:[plan()],status:{pending:0}}));
   return new Response(null,{status:204});
  }) as unknown as typeof fetch;
  const fp=(await buildAudioDisclosure(recipientsFromInfo(info,'http://s'))).fingerprint;
  const router=createV1Router({fetcher,origin:'http://s',flavor:'demo',loadConsent:async()=>consent==='none'?null:{fingerprint:consent==='match'?fp:'b'.repeat(64),decision:'accepted'}});
  return {router,calls};
 }
 it('sends no audio without consent for the current disclosure', async () => {
  for(const c of ['none','stale'] as const){
   const {router,calls}=await setup(c);
   expect(await router.route({kind:'v1.open',videoKey:vkey,keepRehearsal:false},'1')).toEqual({ok:false,failure:'consent_blocked'});
   expect(calls.filter(x=>x.includes('/v1/streams'))).toEqual([]);
  }
 });
 it('lets only the opening tab use a stream, and closeAll closes it', async () => {
  const {router,calls}=await setup('match');
  const opened=await router.route({kind:'v1.open',videoKey:vkey,keepRehearsal:false},'7');
  expect(opened).toEqual({ok:true,streamId:sid});
  const chunk={seq:0,videoStartMs:0,videoEndMs:250,sampleRate:16000,pcm16:'AAAA'};
  expect(await router.route({kind:'v1.audio',streamId:sid,chunk},'8')).toEqual({ok:false,failure:'consent_blocked'});
  expect(await router.route({kind:'v1.audio',streamId:sid,chunk},'7')).toEqual({ok:true});
  const plans=await router.route({kind:'v1.plans',streamId:sid,after:0},'7');
  expect(plans.ok&&'plans' in plans&&plans.plans.length).toBe(1);
  await router.closeAll();
  expect(calls.at(-1)).toBe('DELETE /v1/streams/'+sid);
  expect(router.streams().size).toBe(0);
 });
 it('refuses a stub service in the demo build', async () => {
  const fetcher=(async()=>new Response(JSON.stringify({...info,mode:'stub'}))) as unknown as typeof fetch;
  const router=createV1Router({fetcher,origin:'http://s',flavor:'demo',loadConsent:async()=>null});
  expect(await router.route({kind:'v1.disclosure'},'1')).toEqual({ok:false,failure:'stub_refused'});
 });
 it('reports an unreachable service', async () => {
  const fetcher=(async()=>{throw new TypeError('fetch failed');}) as unknown as typeof fetch;
  const router=createV1Router({fetcher,origin:'http://s',flavor:'demo',loadConsent:async()=>null});
  expect(await router.route({kind:'v1.disclosure'},'1')).toEqual({ok:false,failure:'service_unreachable'});
 });
});
