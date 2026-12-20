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
  const byStart=new Map(this.plans.map(p=>[p.videoStartMs,p]));
  for(const p of fresh)byStart.set(p.videoStartMs,p);
  this.plans=[...byStart.values()].sort((a,b)=>a.videoStartMs-b.videoStartMs);
  this.next=this.plans.findIndex(p=>p.videoStartMs>t);
  if(this.next<0)this.next=this.plans.length;
 }
 /** True when a plan covers video time `t` (the speech there will be signed). */
 has(t:number){return this.plans.some(p=>p.videoStartMs<=t&&t<p.videoEndMs);}
}
