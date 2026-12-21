import { describe, expect, it } from 'vitest';
import { CATCHUP_MAX_LAG_MS, CatchUp, MAX_CATCHUP_RATE, RehearsalTimeline } from './signQueue';
import { buildAudioDisclosure, recipientsFromInfo } from './audioConsent';
import { createV1Router, decodeV1, preparedStatus } from './router';
import type { ServicePlan } from './protocol';

const job='11111111-2222-4333-8444-555555555555';
const vkey='a'.repeat(32);
const vid='dQw4w9WgXcQ';
const p=(start:number,end:number,seq=1):ServicePlan=>({seq,utteranceId:'p'+seq,outcome:'ok',gloss:'HELLO',videoStartMs:start,videoEndMs:end,
 plan:{signs:[{gloss:'HELLO',tokenIndex:0,startMs:0,durationMs:400,holdMs:0,size:1,tempo:1,tension:.5,mouth:null,cues:[]}] as never,
  grammar:[],endMs:400,omitted:[],kinematics:{size:1,tempo:1,tension:.5},roleShift:null}});

describe('whole-video preparation: timeline', () => {
 it('plays sentences that arrive in any order at their speech times, and not ones already passed', () => {
  const t=new RehearsalTimeline([]);
  t.add([p(9000,10000,1)],5000);           // the viewer's spot is done first
  t.add([p(1000,2000,2),p(6000,7000,3)],5000);
  expect(t.due(5500).due).toEqual([]);
  expect(t.due(6100).due.map(x=>x.videoStartMs)).toEqual([6000]);
  expect(t.due(9100).due.map(x=>x.videoStartMs)).toEqual([9000]);
  t.seek(500);                             // scrubbing back plays the earlier one
  expect(t.due(1100).due.map(x=>x.videoStartMs)).toEqual([1000]);
 });
 it('knows which parts are covered', () => {
  const t=new RehearsalTimeline([p(1000,2000)]);
  expect(t.has(1500)).toBe(true);
  expect(t.has(2500)).toBe(false);
 });
 it('still plays a sentence the video reached just before more sentences arrived', () => {
  const t=new RehearsalTimeline([]);
  t.add([p(9000,10000,1)],5000);
  expect(t.due(8900).due).toEqual([]);
  t.add([p(20000,21000,2)],9100);          // a poll lands between the video reaching 9 s and the next due()
  expect(t.due(9200).due.map(x=>x.videoStartMs)).toEqual([9000]);
  expect(t.nextStart(9200)).toBe(20000);
 });
 it('replaces a sentence prepared again', () => {
  const t=new RehearsalTimeline([p(1000,2000,1)]);
  t.add([{...p(1000,2000,2),gloss:'HI'}],0);
  expect(t.size).toBe(1);
  expect(t.due(1100).due[0]!.gloss).toBe('HI');
 });
});

describe('whole-video preparation: messages', () => {
 it('accepts only well-formed requests', () => {
  expect(decodeV1({kind:'v1.prepare',videoKey:vkey,videoId:vid,keepRehearsal:false,fromMs:0})?.kind).toBe('v1.prepare');
  expect(decodeV1({kind:'v1.prepare',videoKey:vkey,videoId:'../../etc',keepRehearsal:false,fromMs:0})).toBeNull();
  expect(decodeV1({kind:'v1.prepare',videoKey:vkey,videoId:vid,keepRehearsal:false,fromMs:0,extra:1})).toBeNull();
  expect(decodeV1({kind:'v1.prepareStatus',jobId:job,after:0,positionMs:1200})?.kind).toBe('v1.prepareStatus');
  expect(decodeV1({kind:'v1.prepareStatus',jobId:'x',after:0,positionMs:0})).toBeNull();
  expect(decodeV1({kind:'v1.prepareClose',jobId:job})?.kind).toBe('v1.prepareClose');
 });
 it('checks the progress shape', () => {
  expect(preparedStatus({phase:'signing',error:null,total:10,finished:4,readyUntilMs:30000,durationMs:600000}))
   .toEqual({phase:'signing',error:null,total:10,finished:4,readyUntilMs:30000,durationMs:600000});
  expect(preparedStatus({phase:'complete',error:null,total:3,finished:3,readyUntilMs:null,durationMs:9000})?.readyUntilMs).toBeNull();
  expect(preparedStatus({phase:'hacking',total:1,finished:0,readyUntilMs:null})).toBeNull();
  expect(preparedStatus({phase:'signing',total:-1,finished:0,readyUntilMs:null})).toBeNull();
 });
});

describe('whole-video preparation: consent and routing', () => {
 const info={contractVersion:'1',mode:'live',prepare:{available:true},
  recipients:[{role:'generation_service',name:'Local service',declaredLocation:'this_device',receives:['video_audio']}]};
 it('says that the video is downloaded, and asks again when that changes', async () => {
  const withPrep=await buildAudioDisclosure(recipientsFromInfo(info,'http://s'));
  const without=await buildAudioDisclosure(recipientsFromInfo({...info,prepare:{available:false}},'http://s'));
  expect(withPrep.summary).toMatch(/downloads the video.s whole audio from YouTube/);
  expect(withPrep.lines.join(' ')).toMatch(/which video you are watching/);
  expect(without.summary).not.toMatch(/YouTube/);
  expect(withPrep.fingerprint).not.toBe(without.fingerprint);
 });
 it('needs consent, keeps a job to its tab, and closes it with the tab', async () => {
  const calls:string[]=[];
  const fetcher=(async(url:string,init?:RequestInit)=>{
   calls.push((init?.method??'GET')+' '+url.replace('http://s',''));
   if(url.endsWith('/v1/info'))return new Response(JSON.stringify(info));
   if(url.endsWith('/v1/prepare'))return new Response(JSON.stringify({jobId:job}),{status:201});
   if(url.endsWith('/status'))return new Response(JSON.stringify({plans:[p(1000,2000)],status:{phase:'signing',error:null,total:5,finished:1,readyUntilMs:2000,durationMs:60000}}));
   return new Response(null,{status:204});
  }) as unknown as typeof fetch;
  const fp=(await buildAudioDisclosure(recipientsFromInfo(info,'http://s'))).fingerprint;
  const blocked=createV1Router({fetcher,origin:'http://s',flavor:'demo',loadConsent:async()=>null});
  expect(await blocked.route({kind:'v1.prepare',videoKey:vkey,videoId:vid,keepRehearsal:false,fromMs:0},'1')).toEqual({ok:false,failure:'consent_blocked'});
  expect(calls.some(c=>c.includes('/v1/prepare'))).toBe(false);
  const router=createV1Router({fetcher,origin:'http://s',flavor:'demo',loadConsent:async()=>({fingerprint:fp,decision:'accepted'})});
  expect(await router.route({kind:'v1.prepare',videoKey:vkey,videoId:vid,keepRehearsal:false,fromMs:0},'7')).toEqual({ok:true,jobId:job});
  expect(await router.route({kind:'v1.prepareStatus',jobId:job,after:0,positionMs:0},'8')).toEqual({ok:false,failure:'consent_blocked'});
  const st=await router.route({kind:'v1.prepareStatus',jobId:job,after:0,positionMs:0},'7');
  expect(st.ok&&'prepare' in st&&st.prepare.finished).toBe(1);
  await router.closeAll('7');
  expect(calls.at(-1)).toBe('DELETE /v1/prepare/'+job);
 });
});

describe('whole-video preparation: keeping step with the video', () => {
 const m=(start:number,end:number,seq:number,durationMs:number):ServicePlan=>({...p(start,end,seq),motion:{durationMs} as never});
 it('signs each sentence to its end, faster when the next one is close', () => {
  const c=new CatchUp();
  expect(c.due([m(0,2000,1,3000)],0,2500)!.rate).toBe(1.2);   // 3 s of signing in the 2.5 s before the next
  c.clear();
  const a=c.due([m(0,2000,1,4000)],0,2500)!;
  expect(a.plan.seq).toBe(1);
  expect(a.rate).toBe(MAX_CATCHUP_RATE);          // 4 s in 2.5 s would need 1.6x; capped
  expect(c.due([m(2500,3500,2,1000)],2500,9000)).toBeNull();   // the next waits for the first to finish
  const b=c.finished(a.id,2600,9000)!;
  expect(b.plan.seq).toBe(2);
  expect(b.lagMs).toBe(100);
  expect(b.rate).toBe(1);                         // plenty of time before the next sentence
  expect(c.counters).toEqual({played:3,cut:0,dropped:0});
 });
 it('cuts a sentence short only when the next would start too late, and keeps only the latest waiting', () => {
  const c=new CatchUp();
  const a=c.due([m(0,1000,1,20000)],0,null)!;
  expect(a.rate).toBe(1);
  expect(c.due([m(1000,2000,2,1000)],1000,1500)).toBeNull();
  expect(c.due([m(1500,2500,3,1000)],1500,null)).toBeNull();   // sentence 2 is dropped for 3
  expect(c.tick(1500+CATCHUP_MAX_LAG_MS,null)).toBeNull();
  const b=c.tick(1501+CATCHUP_MAX_LAG_MS,null)!;
  expect(b.plan.seq).toBe(3);
  expect(c.finished(a.id,6000,null)).toBeNull();   // the cut sentence's late "done" changes nothing
  expect(c.busy).toBe(true);
  expect(c.counters).toEqual({played:2,cut:1,dropped:1});
 });
 it('does not sign a sentence whose speech ended long ago, and forgets everything on a seek', () => {
  const c=new CatchUp();
  const a=c.due([m(0,1000,1,10000)],0,null)!;
  c.due([m(1000,1500,2,1000)],1000,null);
  expect(c.finished(a.id,5600,null)).toBeNull();
  expect(c.counters.dropped).toBe(1);
  c.due([m(6000,7000,3,1000)],6000,null);
  c.clear();
  expect(c.busy).toBe(false);
  expect(c.tick(6100,null)).toBeNull();
 });
});
