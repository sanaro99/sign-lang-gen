/**
 * Service-worker routing for contract v1 (Requirement 12). Every message is validated, audio and
 * stream calls need current consent, and each stream belongs to the tab that opened it.
 */
import { buildAudioDisclosure, InfoError, recipientsFromInfo } from './audioConsent';
import { validTrack } from './captionsBridge';
import type { AudioChunk, AudioDisclosure, MotionHandoff, PrepareStatus, ServicePlan, StreamStatus, V1Failure, V1Reply, V1Request } from './protocol';
import { MAX_PCM16_BASE64, MOTION_VERSION, STREAM_ID, VIDEO_ID, VIDEO_KEY } from './protocol';
import type { StoredConsent } from './settings';

interface Deps {
 fetcher:typeof fetch;
 origin:string;
 /** Origin of the function that switches the hosted server on; '' when there is none. */
 wakeUrl?:string;
 flavor:'demo'|'dev';
 loadConsent:()=>Promise<StoredConsent|null>;
 now?:()=>number;
}
const BASE64=/^[A-Za-z0-9+/]*={0,2}$/;
const fail=(failure:V1Failure):V1Reply=>({ok:false,failure});
const num=(v:unknown,max=1e9)=>typeof v==='number'&&Number.isFinite(v)&&v>=0&&v<=max;

export function decodeV1(raw:unknown):V1Request|null{
 const m=raw as Record<string,unknown>|null;
 if(!m||typeof m!=='object'||typeof m['kind']!=='string')return null;
 const keys=Object.keys(m).sort().join(',');
 const sid=(v:unknown)=>typeof v==='string'&&STREAM_ID.test(v);
 switch(m['kind']){
  case 'v1.disclosure':return keys==='kind'?{kind:'v1.disclosure'}:null;
  case 'v1.wake':return keys==='kind'?{kind:'v1.wake'}:null;
  case 'v1.open':return (keys==='keepRehearsal,kind,videoKey'||keys==='keepRehearsal,kind,prepareJobId,videoKey'&&sid(m['prepareJobId']))
   &&typeof m['videoKey']==='string'&&VIDEO_KEY.test(m['videoKey'])&&typeof m['keepRehearsal']==='boolean'
   ?{kind:'v1.open',videoKey:m['videoKey'],keepRehearsal:m['keepRehearsal'],...(typeof m['prepareJobId']==='string'?{prepareJobId:m['prepareJobId']}:{})}:null;
  case 'v1.audio':{
   const c=m['chunk'] as Record<string,unknown>|null;
   if(keys!=='chunk,kind,streamId'||!sid(m['streamId'])||!c||typeof c!=='object')return null;
   if(Object.keys(c).sort().join(',')!=='pcm16,sampleRate,seq,videoEndMs,videoStartMs')return null;
   if(!Number.isInteger(c['seq'])||!num(c['seq'])||c['sampleRate']!==16000||!num(c['videoStartMs'])||!num(c['videoEndMs']))return null;
   if((c['videoEndMs'] as number)<(c['videoStartMs'] as number)||typeof c['pcm16']!=='string'||c['pcm16'].length>MAX_PCM16_BASE64||!BASE64.test(c['pcm16']))return null;
   return {kind:'v1.audio',streamId:m['streamId'] as string,chunk:c as unknown as AudioChunk};
  }
  case 'v1.reset':return keys==='kind,streamId,videoTimeMs'&&sid(m['streamId'])&&num(m['videoTimeMs'])
   ?{kind:'v1.reset',streamId:m['streamId'] as string,videoTimeMs:m['videoTimeMs'] as number}:null;
  case 'v1.plans':return keys==='after,kind,streamId'&&sid(m['streamId'])&&Number.isInteger(m['after'])&&num(m['after'])
   ?{kind:'v1.plans',streamId:m['streamId'] as string,after:m['after'] as number}:null;
  case 'v1.rehearsal':return keys==='fromMs,kind,toMs,videoKey'&&typeof m['videoKey']==='string'&&VIDEO_KEY.test(m['videoKey'])&&num(m['fromMs'])&&num(m['toMs'])
   ?{kind:'v1.rehearsal',videoKey:m['videoKey'],fromMs:m['fromMs'] as number,toMs:m['toMs'] as number}:null;
  case 'v1.close':return keys==='kind,streamId'&&sid(m['streamId'])?{kind:'v1.close',streamId:m['streamId'] as string}:null;
  case 'v1.prepare':{
   const caps=m['captions']===undefined?undefined:validTrack(m['captions']);
   return (keys==='fromMs,keepRehearsal,kind,videoId,videoKey'||keys==='captions,fromMs,keepRehearsal,kind,videoId,videoKey'&&!!caps)
    &&typeof m['videoKey']==='string'&&VIDEO_KEY.test(m['videoKey'])
    &&typeof m['videoId']==='string'&&VIDEO_ID.test(m['videoId'])&&typeof m['keepRehearsal']==='boolean'&&num(m['fromMs'])
    ?{kind:'v1.prepare',videoKey:m['videoKey'],videoId:m['videoId'],keepRehearsal:m['keepRehearsal'],fromMs:m['fromMs'] as number,
      ...(caps?{captions:caps}:{})}:null;
  }
  case 'v1.prepareStatus':return keys==='after,jobId,kind,positionMs'&&sid(m['jobId'])&&Number.isInteger(m['after'])&&num(m['after'])&&num(m['positionMs'])
   ?{kind:'v1.prepareStatus',jobId:m['jobId'] as string,after:m['after'] as number,positionMs:m['positionMs'] as number}:null;
  case 'v1.prepareClose':return keys==='jobId,kind'&&sid(m['jobId'])?{kind:'v1.prepareClose',jobId:m['jobId'] as string}:null;
  default:return null;
 }
}

const PHASES=['downloading','finding_speech','signing','complete','failed'] as const;
/** Checks the service's preparation progress; null when it is not the expected shape. */
export function preparedStatus(raw:unknown):PrepareStatus|null{
 const s=raw as Record<string,unknown>|null;
 if(!s||typeof s!=='object'||!PHASES.includes(s['phase'] as never))return null;
 const n=(v:unknown)=>typeof v==='number'&&Number.isFinite(v)&&v>=0;
 if(!n(s['total'])||!n(s['finished']))return null;
 const ready=s['readyUntilMs'],dur=s['durationMs'],err=s['error'];
 if(ready!==null&&!n(ready))return null;
 if(dur!==null&&dur!==undefined&&!n(dur))return null;
 return {phase:s['phase'] as PrepareStatus['phase'],error:typeof err==='string'?err.slice(0,40):null,
  total:s['total'] as number,finished:Math.min(s['finished'] as number,s['total'] as number),
  readyUntilMs:ready as number|null,durationMs:(dur??null) as number|null};
}

/** Light structural check of plans from the service; anything odd is dropped, never trusted. */
export function validPlans(raw:unknown):ServicePlan[]{
 if(!Array.isArray(raw))return [];
 const out:ServicePlan[]=[];
 for(const p of raw.slice(0,50) as Record<string,unknown>[]){
  if(!p||typeof p!=='object'||!Number.isInteger(p['seq'])||typeof p['utteranceId']!=='string'||typeof p['outcome']!=='string')continue;
  if(!num(p['videoStartMs'])||!num(p['videoEndMs']))continue;
  const plan=p['plan'] as Record<string,unknown>|undefined;
  if(plan!==undefined){
   const signs=plan['signs'];
   if(!Array.isArray(signs)||signs.length>128||!signs.every(s=>s&&typeof s.gloss==='string'&&s.gloss.length<64&&num(s.startMs)&&num(s.durationMs)))continue;
   if(!Array.isArray(plan['grammar'])||!num(plan['endMs']))continue;
  }
  if(p['motion']!==undefined&&!validMotion(p['motion'])){const {motion:_,...rest}=p;out.push(rest as unknown as ServicePlan);continue;}
  out.push(p as unknown as ServicePlan);
 }
 return out;
}

/** 8 MB of embedded motion per sentence at most (a 47-bone, 60-frame clip is about 30 kB). */
export const MAX_MOTION_CLIP_CHARS=8*1024*1024;
/**
 * Structural check of an slg-motion/1 handoff. A handoff that fails is removed from its plan (the plan itself
 * is still signed the older way), never passed to the avatar.
 */
export function validMotion(m:unknown):m is MotionHandoff{
 if(!m||typeof m!=='object')return false;
 const h=m as Record<string,unknown>;
 if(h['version']!==MOTION_VERSION||typeof h['label']!=='string')return false;
 const signs=h['signs'],bones=h['bones'],clips=h['clips'],face=h['face'];
 if(!Array.isArray(signs)||signs.length>128||!Array.isArray(bones)||bones.length>128||!bones.every(b=>typeof b==='string'&&b.length<48))return false;
 if(!clips||typeof clips!=='object'||Array.isArray(clips))return false;
 const entries=Object.entries(clips as Record<string,unknown>);
 if(entries.length>96)return false;
 let chars=0;
 for(const [,c] of entries){
  const q=c as Record<string,unknown>|null;
  if(!q||typeof q['q16']!=='string'||!Number.isInteger(q['frames'])||q['bones']!==bones.length)return false;
  chars+=(q['q16'] as string).length;
  if(chars>MAX_MOTION_CLIP_CHARS||(q['q16'] as string).length!==Math.ceil((q['frames'] as number)*bones.length*8/3)*4)return false;
 }
 const kinds=new Set(['clip','fingerspell','procedural','missing']);
 for(const s of signs as Record<string,unknown>[]){
  if(!s||typeof s!=='object'||typeof s['gloss']!=='string'||!kinds.has(s['kind'] as string))return false;
  if(!num(s['startMs'])||!num(s['durationMs'])||!num(s['holdMs']))return false;
  if(s['kind']==='clip'&&!(typeof s['clip']==='string'&&s['clip'] in (clips as object)))return false;
  if(s['kind']==='fingerspell'&&!(Array.isArray(s['letters'])&&s['letters'].every(k=>typeof k==='string'&&k in (clips as object))))return false;
 }
 if(!face||typeof face!=='object')return false;
 const f=face as Record<string,unknown>;
 if(!num(f['stepMs'])||(f['stepMs'] as number)<=0||!Array.isArray(f['channels'])||!Array.isArray(f['frames'])||(f['frames'] as unknown[]).length>20000)return false;
 return true;
}

export function createV1Router(deps:Deps){
 const owners=new Map<string,string>();           // streamId -> tab
 const jobs=new Map<string,string>();             // whole-video preparation jobId -> tab
 let cached:{at:number;disclosure:AudioDisclosure}|null=null;
 const now=deps.now??(()=>Date.now());
 const call=async(path:string,init:RequestInit={},timeoutMs=8000)=>{
  const r=await deps.fetcher(deps.origin+path,{...init,cache:'no-store',signal:AbortSignal.timeout(timeoutMs),
   headers:{'Content-Type':'application/json',...init.headers}});
  return r;
 };
 async function disclosure(force=false):Promise<AudioDisclosure>{
  if(!force&&cached&&now()-cached.at<30_000)return cached.disclosure;
  // A switched-off server never answers, so with a wake address the wait for it is short.
  const r=await call('/v1/info',{method:'POST'},deps.wakeUrl?4000:8000);
  if(r.status!==200)throw new InfoError('info '+r.status);
  const info=await r.json() as {mode?:unknown};
  if(deps.flavor==='demo'&&info.mode==='stub')throw new StubError();
  const d=await buildAudioDisclosure(recipientsFromInfo(info,deps.origin));
  cached={at:now(),disclosure:d};
  return d;
 }
 async function consented():Promise<boolean>{
  const c=await deps.loadConsent();
  if(!c||c.decision!=='accepted')return false;
  return (await disclosure()).fingerprint===c.fingerprint;
 }
 async function route(raw:unknown,tab:string):Promise<V1Reply>{
  const msg=decodeV1(raw);
  if(!msg)return fail('malformed');
  try{
   if(msg.kind==='v1.disclosure')return {ok:true,disclosure:await disclosure(true)};
   if(msg.kind==='v1.wake'){
    if(!deps.wakeUrl)return fail('service_error');
    const r=await deps.fetcher(deps.wakeUrl+'/',{method:'POST',cache:'no-store',signal:AbortSignal.timeout(15_000)});
    const state=r.status===200?(await r.json() as {state?:unknown}).state:null;
    return typeof state==='string'?{ok:true,server:state.slice(0,20)}:fail('service_error');
   }
   if(msg.kind==='v1.close'){
    if(owners.get(msg.streamId)!==tab)return {ok:true};
    owners.delete(msg.streamId);
    await call('/v1/streams/'+msg.streamId,{method:'DELETE'},3000).catch(()=>{});
    return {ok:true};
   }
   if(msg.kind==='v1.prepareClose'){
    if(jobs.get(msg.jobId)!==tab)return {ok:true};
    jobs.delete(msg.jobId);
    await call('/v1/prepare/'+msg.jobId,{method:'DELETE'},3000).catch(()=>{});
    return {ok:true};
   }
   if(!(await consented()))return fail('consent_blocked');
   if(msg.kind==='v1.prepare'){
    if(msg.captions&&!(await disclosure()).captions)return fail('service_error');   // not in what the viewer agreed to
    const r=await call('/v1/prepare',{method:'POST',body:JSON.stringify({videoKey:msg.videoKey,videoId:msg.videoId,keepRehearsal:msg.keepRehearsal,
     fromMs:msg.fromMs,...(msg.captions?{captions:msg.captions}:{})})});
    if(r.status!==201)return fail('service_error');
    const id=(await r.json() as {jobId?:unknown}).jobId;
    if(typeof id!=='string'||!STREAM_ID.test(id))return fail('malformed');
    jobs.set(id,tab);
    return {ok:true,jobId:id};
   }
   if(msg.kind==='v1.prepareStatus'){
    if(jobs.get(msg.jobId)!==tab)return fail('consent_blocked');
    const r=await call(`/v1/prepare/${msg.jobId}/status`,{method:'POST',body:JSON.stringify({after:msg.after,positionMs:msg.positionMs})});
    if(r.status!==200)return fail('service_error');
    const body=await r.json() as {plans?:unknown;status?:unknown};
    const st=preparedStatus(body.status);
    return st?{ok:true,plans:validPlans(body.plans),prepare:st}:fail('malformed');
   }
   if(msg.kind==='v1.open'){
    const r=await call('/v1/streams',{method:'POST',body:JSON.stringify({videoKey:msg.videoKey,keepRehearsal:msg.keepRehearsal,
     ...(msg.prepareJobId?{prepareJobId:msg.prepareJobId}:{})})});
    if(r.status!==201)return fail('service_error');
    const id=(await r.json() as {streamId?:unknown}).streamId;
    if(typeof id!=='string'||!STREAM_ID.test(id))return fail('malformed');
    owners.set(id,tab);
    return {ok:true,streamId:id};
   }
   if(msg.kind==='v1.rehearsal'){
    const r=await call('/v1/rehearsal',{method:'POST',body:JSON.stringify({videoKey:msg.videoKey,fromMs:msg.fromMs,toMs:msg.toMs})});
    if(r.status!==200)return fail('service_error');
    return {ok:true,plans:validPlans((await r.json() as {plans?:unknown}).plans)};
   }
   if(owners.get(msg.streamId)!==tab)return fail('consent_blocked');
   if(msg.kind==='v1.audio'){
    const r=await call(`/v1/streams/${msg.streamId}/audio`,{method:'POST',body:JSON.stringify(msg.chunk)});
    return r.status===204?{ok:true}:fail('service_error');
   }
   if(msg.kind==='v1.reset'){
    const r=await call(`/v1/streams/${msg.streamId}/reset`,{method:'POST',body:JSON.stringify({videoTimeMs:msg.videoTimeMs})});
    return r.status===204?{ok:true}:fail('service_error');
   }
   // POST, because Chromium sends no Origin header on an extension's GET requests.
   const r=await call(`/v1/streams/${msg.streamId}/plans`,{method:'POST',body:JSON.stringify({after:msg.after})});
   if(r.status!==200)return fail('service_error');
   const body=await r.json() as {plans?:unknown;status?:StreamStatus};
   return body.status?{ok:true,plans:validPlans(body.plans),status:body.status}:{ok:true,plans:validPlans(body.plans)};
  }catch(e){
   if(e instanceof StubError)return fail('stub_refused');
   if(e instanceof InfoError)return fail('service_error');
   return fail('service_unreachable');
  }
 }
 /** Consent withdrawn or changed: close every stream so the service drops its audio. */
 async function closeAll(tab?:string){
  const ids=[...owners].filter(([,t])=>tab===undefined||t===tab).map(([id])=>id);
  for(const id of ids){owners.delete(id);await call('/v1/streams/'+id,{method:'DELETE'},3000).catch(()=>{});}
  const jids=[...jobs].filter(([,t])=>tab===undefined||t===tab).map(([id])=>id);
  for(const id of jids){jobs.delete(id);await call('/v1/prepare/'+id,{method:'DELETE'},3000).catch(()=>{});}
 }
 return {route,closeAll,streams:()=>new Map(owners)};
}
class StubError extends Error {}
