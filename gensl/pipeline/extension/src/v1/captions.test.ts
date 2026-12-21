import { describe, expect, it } from 'vitest';
import { buildAudioDisclosure, recipientsFromInfo } from './audioConsent';
import { cuesFromJson3, validTrack } from './captionsBridge';
import { createV1Router, decodeV1 } from './router';

const vkey='a'.repeat(32),vid='dQw4w9WgXcQ',job='0b6c2f5e-7a1d-4c3e-9f00-1234567890ab';
const track={kind:'asr' as const,lang:'en',cues:[{startMs:400,endMs:1600,words:[[0,'where'],[300,'is']] as [number,string][]}]};

describe('captions from the player (json3)', () => {
 it('keeps word times from speech-recognition tracks', () => {
  const json={events:[
   {tStartMs:0,dDurationMs:5000,id:1,wpWinPosId:1},                                   // a window event, no text
   {tStartMs:400,dDurationMs:1200,segs:[{utf8:'where'},{utf8:' is',tOffsetMs:300},{utf8:' it?',tOffsetMs:700}]},
   {tStartMs:1600,dDurationMs:10,aAppend:1,segs:[{utf8:'\n'}]},                       // a line break only
  ]};
  expect(cuesFromJson3(json)).toEqual([{startMs:400,endMs:1600,words:[[0,'where'],[300,'is'],[700,'it?']]}]);
 });
 it('keeps uploaded captions as lines of text', () => {
  expect(cuesFromJson3({events:[{tStartMs:2000,dDurationMs:1500,segs:[{utf8:'Hello\nthere.'}]}]}))
   .toEqual([{startMs:2000,endMs:3500,text:'Hello there.'}]);
 });
 it('ignores anything that is not json3', () => {
  expect(cuesFromJson3(null)).toEqual([]);
  expect(cuesFromJson3({events:'no'})).toEqual([]);
  expect(cuesFromJson3({events:[{tStartMs:-1,segs:[{utf8:'x'}]}]})).toEqual([]);
 });
 it('checks a track before it is sent on', () => {
  expect(validTrack(track)).toEqual(track);
  expect(validTrack({...track,kind:'other'})).toBeNull();
  expect(validTrack({...track,cues:[]})).toBeNull();
  expect(validTrack({...track,cues:[{startMs:5,endMs:1}]})).toBeNull();
  expect(validTrack({...track,cues:[{startMs:0,endMs:1,words:[[0,7]]}]})).toBeNull();
  expect(validTrack({...track,cues:[{startMs:0,endMs:1,text:'x'.repeat(601)}]})).toBeNull();
 });
});

describe('captions through the service worker', () => {
 it('accepts captions on prepare and a job on open, and nothing else new', () => {
  expect(decodeV1({kind:'v1.prepare',videoKey:vkey,videoId:vid,keepRehearsal:false,fromMs:0,captions:track}))
   .toEqual({kind:'v1.prepare',videoKey:vkey,videoId:vid,keepRehearsal:false,fromMs:0,captions:track});
  expect(decodeV1({kind:'v1.prepare',videoKey:vkey,videoId:vid,keepRehearsal:false,fromMs:0,captions:{kind:'asr'}})).toBeNull();
  expect(decodeV1({kind:'v1.open',videoKey:vkey,keepRehearsal:false,prepareJobId:job}))
   .toEqual({kind:'v1.open',videoKey:vkey,keepRehearsal:false,prepareJobId:job});
  expect(decodeV1({kind:'v1.open',videoKey:vkey,keepRehearsal:false,prepareJobId:'../x'})).toBeNull();
  expect(decodeV1({kind:'v1.open',videoKey:vkey,keepRehearsal:false,other:1})).toBeNull();
 });
 it('sends the captions and the job to the service', async () => {
  const info={contractVersion:'1',mode:'live',prepare:{available:false,captions:true},
   recipients:[{role:'generation_service',name:'Local service',declaredLocation:'this_device',receives:['video_audio']}]};
  const bodies:Record<string,unknown>={};
  const fetcher=(async(url:string,init?:RequestInit)=>{
   const path=url.replace('http://s','');
   if(init?.body)bodies[path]=JSON.parse(String(init.body));
   if(path==='/v1/info')return new Response(JSON.stringify(info));
   if(path==='/v1/prepare')return new Response(JSON.stringify({jobId:job}),{status:201});
   if(path==='/v1/streams')return new Response(JSON.stringify({streamId:job}),{status:201});
   return new Response(null,{status:204});
  }) as unknown as typeof fetch;
  const fp=(await buildAudioDisclosure(recipientsFromInfo(info,'http://s'))).fingerprint;
  const router=createV1Router({fetcher,origin:'http://s',flavor:'demo',loadConsent:async()=>({fingerprint:fp,decision:'accepted'})});
  expect(await router.route({kind:'v1.prepare',videoKey:vkey,videoId:vid,keepRehearsal:false,fromMs:0,captions:track},'1')).toEqual({ok:true,jobId:job});
  expect((bodies['/v1/prepare'] as {captions:unknown}).captions).toEqual(track);
  expect(await router.route({kind:'v1.open',videoKey:vkey,keepRehearsal:false,prepareJobId:job},'1')).toEqual({ok:true,streamId:job});
  expect((bodies['/v1/streams'] as {prepareJobId:unknown}).prepareJobId).toBe(job);
 });
 it('does not send captions the viewer was not told about', async () => {
  const info={contractVersion:'1',mode:'live',prepare:{available:true},
   recipients:[{role:'generation_service',name:'Local service',declaredLocation:'this_device',receives:['video_audio']}]};
  const paths:string[]=[];
  const fetcher=(async(url:string)=>{
   paths.push(url.replace('http://s',''));
   return url.endsWith('/v1/info')?new Response(JSON.stringify(info)):new Response(JSON.stringify({jobId:job}),{status:201});
  }) as unknown as typeof fetch;
  const fp=(await buildAudioDisclosure(recipientsFromInfo(info,'http://s'))).fingerprint;
  const router=createV1Router({fetcher,origin:'http://s',flavor:'demo',loadConsent:async()=>({fingerprint:fp,decision:'accepted'})});
  expect(await router.route({kind:'v1.prepare',videoKey:vkey,videoId:vid,keepRehearsal:false,fromMs:0,captions:track},'1')).toEqual({ok:false,failure:'service_error'});
  expect(paths).not.toContain('/v1/prepare');
 });
 it('tells the viewer that captions are sent, and asks again when that changes', async () => {
  const base={contractVersion:'1',mode:'live',prepare:{available:false},
   recipients:[{role:'generation_service',name:'Local service',declaredLocation:'this_device',receives:['video_audio']}]};
  const without=await buildAudioDisclosure(recipientsFromInfo(base,'http://s'));
  const withCaps=await buildAudioDisclosure(recipientsFromInfo({...base,prepare:{available:false,captions:true}},'http://s'));
  expect(withCaps.lines.join(' ')).toMatch(/captions/);
  expect(withCaps.summary).toMatch(/captions/);
  expect(withCaps.captions).toBe(true);
  expect(without.captions).toBe(false);
  expect(without.lines.join(' ')).not.toMatch(/captions/);
  expect(withCaps.fingerprint).not.toBe(without.fingerprint);
 });
});
