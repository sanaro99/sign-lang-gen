/**
 * Consecutive-interpreter scheduling (decision D3, 2026-12-06): each sentence is signed as soon as
 * its plan is ready, one at a time. The avatar is only given a new item when it is idle, so queued
 * items can always be dropped. Pure and time-free, so it is unit tested directly.
 *
 * Rehearsal plans (from a previous playback) are instead released by video time, aligned to speech.
 */
import type { ServicePlan } from './protocol';

export const MAX_WAITING=2;          // more than this and the oldest waiting plan is dropped (catching up)
/** How long past a sentence's planned length the queue waits for the avatar to say it finished. */
export const PLAY_GRACE_MS=15_000;

export interface QueueCounters {received:number; played:number; droppedBehind:number; droppedStale:number; empty:number}

export class SignQueue {
 private waiting:ServicePlan[]=[];
 private busy=false;
 private seen=new Set<string>();
 counters:QueueCounters={received:0,played:0,droppedBehind:0,droppedStale:0,empty:0};

 /** Live plan arrived. Returns true when it was accepted into the queue. */
 offer(plan:ServicePlan):boolean{
  const key=plan.utteranceId+'@'+plan.videoStartMs;
  if(this.seen.has(key))return false;
  this.seen.add(key);
  this.counters.received++;
  if(plan.outcome!=='ok'&&plan.outcome!=='truncated'||!plan.plan?.signs.length){this.counters.empty++;return false;}
  this.waiting.push(plan);
  while(this.waiting.length>MAX_WAITING){this.waiting.shift();this.counters.droppedBehind++;}
  return true;
 }

 /** Next plan for the avatar, if it is idle. Marks the avatar busy. */
 next():{plan:ServicePlan;moreQueued:boolean}|null{
  if(this.busy||this.waiting.length===0)return null;
  const plan=this.waiting.shift()!;
  this.busy=true;this.counters.played++;
  return {plan,moreQueued:this.waiting.length>0};
 }

 /** The avatar finished (or was stopped). */
 done(){this.busy=false;}

 get isBusy(){return this.busy;}
 get waitingCount(){return this.waiting.length;}

 /** Seek or new video: forget everything queued. Plans already seen stay ignored. */
 clear(){this.waiting=[];this.busy=false;}

 /** Plans are keyed by utterance per stream epoch; a new stream starts a new key space. */
 resetSeen(){this.seen.clear();}
}

/**
 * Waits for `work` (the avatar playing one sentence), but not forever: resolves null once `budgetMs` of time in which
 * signing could move (`running()`: the video plays and the tab is visible) has passed with no answer. The avatar's
 * timeline stands still while the video is paused or the tab is hidden, so that time is not counted.
 * Without this, one lost reply from the avatar left the queue busy for good and nothing was signed again.
 */
export function settleWithin<T>(work:Promise<T>,budgetMs:number,running:()=>boolean,stepMs=500):Promise<T|null>{
 return new Promise<T|null>((resolve,reject)=>{
  let used=0;
  const timer=setInterval(()=>{if(running())used+=stepMs;if(used>=budgetMs){clearInterval(timer);resolve(null);}},stepMs);
  work.then(v=>{clearInterval(timer);resolve(v);},(e:unknown)=>{clearInterval(timer);reject(e);});
 });
}

/**
 * Rehearsal timeline: cached plans released when the video reaches their start. Plans whose speech
 * already ended more than `graceMs` ago are skipped, so a seek never replays old sentences.
 */
export class RehearsalTimeline {
 private plans:ServicePlan[];
 private next=0;
 constructor(plans:readonly ServicePlan[],private readonly graceMs=1500){
  this.plans=[...plans].filter(p=>p.plan?.signs.length).sort((a,b)=>a.videoStartMs-b.videoStartMs);
 }
 get size(){return this.plans.length;}
 /** Plans due at video time `t`; skipped plans are counted in `stale`. */
 due(t:number):{due:ServicePlan[];stale:number}{
  const due:ServicePlan[]=[];let stale=0;
  while(this.next<this.plans.length&&this.plans[this.next]!.videoStartMs<=t){
   const p=this.plans[this.next++]!;
   if(p.videoEndMs+this.graceMs<t)stale++;else due.push(p);
  }
  return {due,stale};
 }
 seek(t:number){this.next=this.plans.findIndex(p=>p.videoEndMs>t);if(this.next<0)this.next=this.plans.length;}
 /**
  * More plans, as whole-video preparation finishes them (any order). A plan whose start the video has
  * already passed (`t`) waits for the next seek; one still ahead plays when the video reaches it.
  * A plan for the same sentence (same start) replaces the older one.
  */
 add(more:readonly ServicePlan[],t:number){
  const fresh=more.filter(p=>p.plan?.signs.length);
  if(!fresh.length)return;
  // Plans not yet released stay so: a plan the video reached since the last due() call is still released by the
  // next one (it used to be skipped for good when new plans arrived in between).
  const cursor=this.plans[this.next]?.videoStartMs??Infinity;
  const byStart=new Map(this.plans.map(p=>[p.videoStartMs,p]));
  for(const p of fresh)byStart.set(p.videoStartMs,p);
  this.plans=[...byStart.values()].sort((a,b)=>a.videoStartMs-b.videoStartMs);
  this.next=this.plans.findIndex(p=>p.videoStartMs>=cursor||p.videoStartMs>t);
  if(this.next<0)this.next=this.plans.length;
 }
 /** True when a plan covers video time `t` (the speech there will be signed). */
 has(t:number){return this.plans.some(p=>p.videoStartMs<=t&&t<p.videoEndMs);}
 /** Start of the next plan after video time `t`, or null when none is known. */
 nextStart(t:number):number|null{return this.plans.find(p=>p.videoStartMs>t)?.videoStartMs??null;}
}

/** Fastest the avatar plays a sentence to keep up with the video. On top of the planner's own pace (recorded signs at
 * most 1.8x their recorded speed, letters at least 230 ms), so at most about 2.2x and 190 ms. 1.3 showed 4 more signs
 * of 97 on the replay below; 1.0 showed 14 fewer. */
export const MAX_CATCHUP_RATE=1.2;
/** A sentence waiting this long after its speech started cuts the one being signed short. */
export const CATCHUP_MAX_LAG_MS=3000;
/** A sentence whose speech ended this long ago is no longer signed. */
export const CATCHUP_STALE_MS=4000;

/**
 * Signing prepared sentences in step with the video. Signing a sentence takes longer than saying it (recorded
 * signs, fingerspelling), so sentences overlap. Each sentence is signed to its end when it can be: the next one
 * waits, the avatar speeds up a little to fit the time before the next sentence, and only a sentence that would
 * start more than CATCHUP_MAX_LAG_MS late cuts the current one short. When several are waiting only the latest
 * is kept. Replayed on the plans of the first 66 s of a NASA video (21 sentences, 97 signs, each sentence taking
 * its planned time): 68 signs shown instead of 53, and 10 sentences signed to the end instead of 4, at most 3 s
 * behind the speaker. Pure and time-free (video time is passed in), so it is unit tested directly.
 */
export class CatchUp {
 private playing:{id:number;plan:ServicePlan}|null=null;
 private waiting:ServicePlan|null=null;
 private ids=0;
 counters={played:0,cut:0,dropped:0};

 /** Plans the video has reached. Returns the one to start now, if any. */
 due(plans:readonly ServicePlan[],t:number,nextStart:number|null):Start|null{
  for(const p of plans){if(this.waiting)this.counters.dropped++;this.waiting=p;}
  return this.tick(t,nextStart);
 }
 /** Called often: starts the waiting sentence when the avatar is free, or when it would otherwise fall too far behind. */
 tick(t:number,nextStart:number|null):Start|null{
  const w=this.waiting;
  if(!w)return null;
  if(this.playing&&t-w.videoStartMs<=CATCHUP_MAX_LAG_MS)return null;
  this.waiting=null;
  if(t>w.videoEndMs+CATCHUP_STALE_MS){this.counters.dropped++;return null;}
  if(this.playing)this.counters.cut++;
  return this.start(w,t,nextStart);
 }
 /** The avatar finished (or stopped) the sentence `id`. Returns the next one to start, if one is waiting. */
 finished(id:number,t:number,nextStart:number|null):Start|null{
  if(this.playing?.id!==id)return null;          // an older sentence, already cut short
  this.playing=null;
  return this.tick(t,nextStart);
 }
 /** Seek, ad or stop: forget the waiting sentence and the one playing. */
 clear(){this.playing=null;this.waiting=null;}
 get busy(){return !!this.playing;}

 private start(plan:ServicePlan,t:number,nextStart:number|null):Start{
  const id=++this.ids;
  this.playing={id,plan};this.counters.played++;
  const need=plan.motion?.durationMs??0;
  const room=(nextStart??Infinity)-t;
  const rate=need>0&&room>0?Math.min(MAX_CATCHUP_RATE,Math.max(1,need/room)):need>0&&nextStart!==null?MAX_CATCHUP_RATE:1;
  return {id,plan,rate:Math.round(rate*100)/100,lagMs:Math.max(0,t-plan.videoStartMs)};
 }
}
export interface Start {id:number;plan:ServicePlan;rate:number;lagMs:number}
