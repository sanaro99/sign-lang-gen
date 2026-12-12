import { describe, expect, it } from 'vitest';
import { RehearsalTimeline } from './signQueue';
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
