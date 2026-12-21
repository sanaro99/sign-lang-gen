import { describe, expect, it } from 'vitest';
import { createV1Router } from './router';
import type { V1Reply, V1Request } from './protocol';
import { GIVE_UP_MS, reachServer, STARTING, STILL_STARTING, WAKE_EVERY_MS } from './wake';

const UP={ok:true,disclosure:{fingerprint:'a'.repeat(64),summary:'',lines:[],allOnDevice:false,captions:true}} as V1Reply;
const DOWN={ok:false,failure:'service_unreachable'} as V1Reply;

/** A server that answers `upAfterMs` after it is first switched on, on a clock the test moves. */
function world(o:{upAfterMs?:number;canWake?:boolean;visible?:()=>boolean;wake?:V1Reply;down?:V1Reply;cancelAt?:number}={}){
 let t=0,wokeAt:number|null=null;
 const sent:string[]=[],texts:string[]=[],wakes:number[]=[];
 const run=()=>reachServer({
  send:async(m:V1Request)=>{
   sent.push(m.kind);
   if(m.kind==='v1.wake'){wakes.push(t);const w=o.wake??{ok:true,server:'pending'} as V1Reply;if(w.ok)wokeAt??=t;return w;}
   return wokeAt!==null&&t-wokeAt>=(o.upAfterMs??40_000)?UP:o.down??DOWN;
  },
  canWake:o.canWake??true,cancelled:()=>o.cancelAt!==undefined&&t>=o.cancelAt,visible:o.visible??(()=>true),
  waiting:x=>texts.push(x),now:()=>t,sleep:async ms=>{t+=ms;},
 });
 return {run,sent,texts,wakes,time:()=>t};
}

describe('switching a hosted server on', () => {
 it('wakes a stopped server and waits until it answers', async () => {
  const w=world();
  expect(await w.run()).toEqual(UP);
  expect(w.time()).toBe(40_000);
  expect(new Set(w.texts)).toEqual(new Set([STARTING]));
  expect(w.wakes).toEqual([0,WAKE_EVERY_MS]);      // asked again, in case it was just switching off
 });
 it('treats an error from the web server as still starting', async () => {
  expect(await world({down:{ok:false,failure:'service_error'}}).run()).toEqual(UP);
 });
 it('asks once and reports the failure without a wake address', async () => {
  const w=world({canWake:false});
  expect(await w.run()).toEqual(DOWN);
  expect(w.sent).toEqual(['v1.disclosure']);
 });
 it('says so at once when nothing can switch it on', async () => {
  const w=world({wake:{ok:false,failure:'service_error'}});
  expect(await w.run()).toEqual(DOWN);
  expect(w.time()).toBe(0);
 });
 it('never switches the server on from a tab nobody is looking at', async () => {
  let shown=false;
  const w=world({visible:()=>shown,cancelAt:60_000});
  expect(await w.run()).toBeNull();
  expect(w.wakes).toEqual([]);
  shown=true;
  const v=world({visible:()=>shown});
  await v.run();
  expect(v.wakes.length).toBeGreaterThan(0);
 });
 it('stops when the viewer moves on, and gives up in the end', async () => {
  expect(await world({cancelAt:8000}).run()).toBeNull();
  const w=world({upAfterMs:Infinity});
  expect(await w.run()).toEqual(DOWN);
  expect(w.time()).toBeGreaterThan(GIVE_UP_MS);
  expect(w.texts.at(-1)).toBe(STILL_STARTING);
 });
});

describe('wake request', () => {
 const router=(wakeUrl:string|undefined,reply:()=>Response)=>{
  const calls:string[]=[];
  const fetcher=(async(url:string,init?:RequestInit)=>{calls.push(`${init?.method} ${url} ${init?.body??''}`.trim());return reply();}) as unknown as typeof fetch;
  return {calls,r:createV1Router({fetcher,origin:'http://s',flavor:'demo',loadConsent:async()=>null,...(wakeUrl?{wakeUrl}:{})})};
 };
 it('goes to the wake address only, and carries nothing', async () => {
  const {r,calls}=router('https://w.example',()=>new Response('{"state":"pending"}'));
  expect(await r.route({kind:'v1.wake'},'1')).toEqual({ok:true,server:'pending'});
  expect(calls).toEqual(['POST https://w.example/']);
  expect(await r.route({kind:'v1.wake',videoId:'x'},'1')).toEqual({ok:false,failure:'malformed'});
 });
 it('fails without an address or when refused', async () => {
  const none=router(undefined,()=>new Response('{}'));
  expect(await none.r.route({kind:'v1.wake'},'1')).toEqual({ok:false,failure:'service_error'});
  expect(none.calls).toEqual([]);
  const no=router('https://w.example',()=>new Response('{"error":"unauthorized"}',{status:401}));
  expect(await no.r.route({kind:'v1.wake'},'1')).toEqual({ok:false,failure:'service_error'});
 });
});
