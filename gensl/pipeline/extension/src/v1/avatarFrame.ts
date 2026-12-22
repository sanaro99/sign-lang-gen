/**
 * The Bruce avatar in an extension-page iframe, driven through its postMessage interface
 * (gensl/DRIVING.md). Replies are accepted only from that frame and origin.
 */
import type { AvatarItem } from './avatarItem';
import { MOTION_VERSION, type MotionHandoff } from './protocol';
import type { View } from './view';

export interface PlayResult {stopped:boolean; skipped:string[]; seconds:number}
/** What the avatar measured while playing a motion handoff (sign start times, face samples, joint continuity). */
export interface MotionReport extends PlayResult {
 plannedSeconds:number;
 signs:{gloss:string;kind:string;plannedMs:number;startedMs:number|null}[];
 continuity:Record<string,{maxDegPer60fpsFrame:number;bone:string;frames:number}>;
 face:{tMs:number;plannedBrowUp:number;shownBrowUp:number|null;headPitchDeg:number}[];
}

export class AvatarFrame {
 readonly iframe:HTMLIFrameElement;
 private readonly origin:string;
 private nextId=1;
 private waiting=new Map<number,(m:Record<string,unknown>)=>void>();
 ready=false;
 /** The avatar plays slg-motion/1 handoffs (recorded motion, face track). */
 motion=false;
 signs:string[]=[];
 onReady:()=>void=()=>{};
 onError:(message:string)=>void=()=>{};
 /** Where the character is in the frame, as fractions (the avatar page reports it as he moves). */
 onBounds:(box:unknown)=>void=()=>{};
 private listener=(e:MessageEvent)=>this.receive(e);
 private rate=1;      // the speed the avatar should have; a page that loads again starts at 1
 private loads=0;

 constructor(){
  const url=new URL(chrome.runtime.getURL('avatar/avatar.html'));
  url.searchParams.set('embed','1');url.searchParams.set('caption','0');
  url.searchParams.set('bg','none');   // only the character is drawn; the overlay decides what goes behind him
  this.origin=url.origin;
  this.iframe=document.createElement('iframe');
  this.iframe.src=url.href;
  this.iframe.title='ASL signing avatar';
  this.iframe.setAttribute('aria-label','ASL signing avatar');
  this.iframe.allow='';
  // Same color-scheme as the avatar page, or Chrome paints the frame opaque instead of see-through.
  // Hidden until the avatar is ready, so its loading page never shows; then it fades in.
  this.iframe.style.cssText='border:0;width:100%;height:100%;display:block;background:transparent;color-scheme:dark;opacity:0;transition:opacity .4s';
  this.iframe.addEventListener('load',()=>{if(++this.loads>1)this.lost();});
  window.addEventListener('message',this.listener);
 }

 /** The avatar page loaded again (the browser does this when the window is moved in the page): what it was asked
  * before will never be answered, so those waits end as "stopped" and the next sentence can be signed. */
 private lost(){
  this.ready=false;this.iframe.style.opacity='0';
  this.settleAll();
 }
 private settleAll(){
  const open=[...this.waiting.values()];
  this.waiting.clear();
  for(const r of open)r({type:'gensl.done',stopped:true,skipped:[],seconds:0});
 }

 private receive(e:MessageEvent){
  if(e.source!==this.iframe.contentWindow||e.origin!==this.origin)return;
  const m=e.data as Record<string,unknown>|null;
  if(!m||typeof m!=='object'||typeof m['type']!=='string')return;
  if(m['type']==='gensl.ready'){
   if(this.ready)this.settleAll();            // ready a second time: it loaded again
   this.ready=true;
   if(this.rate!==1)void this.send({type:'gensl.speed',value:this.rate});
   this.iframe.style.opacity='1';
   this.motion=Array.isArray(m['motion'])&&(m['motion'] as unknown[]).includes(MOTION_VERSION);
   this.signs=Array.isArray(m['signs'])?(m['signs'] as unknown[]).filter((s):s is string=>typeof s==='string'):[];
   this.onReady();
  }
  if(m['type']==='gensl.bounds')this.onBounds(m);
  if(m['type']==='gensl.error')this.onError(String(m['message']??'avatar error'));
  const id=m['id'];
  if(typeof id==='number'&&this.waiting.has(id)){this.waiting.get(id)!(m);this.waiting.delete(id);}
 }

 private send(msg:Record<string,unknown>):Promise<Record<string,unknown>>{
  const win=this.iframe.contentWindow;
  if(!win)return Promise.reject(new Error('avatar frame not attached'));
  const id=this.nextId++;
  return new Promise(resolve=>{this.waiting.set(id,resolve);win.postMessage({...msg,id},this.origin);});
 }

 async play(item:AvatarItem):Promise<PlayResult>{
  const r=await this.send({type:'gensl.play',...item});
  if(r['type']==='gensl.error')throw new Error(String(r['message']));
  return {stopped:r['stopped']===true,skipped:Array.isArray(r['skipped'])?(r['skipped'] as string[]):[],seconds:Number(r['seconds'])||0};
 }
 /** `rate` plays this sentence faster (1 = as planned), to keep step with the video. */
 async playMotion(handoff:MotionHandoff,opts:{rest:boolean;rate?:number}):Promise<MotionReport>{
  const r=await this.send({type:'gensl.motion',handoff,rest:opts.rest,...opts.rate&&opts.rate!==1?{rate:opts.rate}:{}});
  if(r['type']==='gensl.error')throw new Error(String(r['message']));
  return {...(r as unknown as MotionReport),stopped:r['stopped']===true,skipped:Array.isArray(r['skipped'])?(r['skipped'] as string[]):[],seconds:Number(r['seconds'])||0};
 }
 stop(){return this.send({type:'gensl.stop'}).catch(()=>({}));}
 /** How fast signing moves: 0 while the video is paused, 1 while it plays. Only a change is sent. */
 speed(value:number){
  if(value===this.rate)return;
  this.rate=value;
  if(this.ready)void this.send({type:'gensl.speed',value}).catch(()=>({}));
 }
 /** Turn or zoom the 3D view (an avatar page without gensl.view simply ignores it). */
 view(v:View){if(!this.ready)return Promise.resolve({});return this.send({type:'gensl.view',...v}).catch(()=>({}));}

 dispose(){
  window.removeEventListener('message',this.listener);
  this.settleAll();
  this.iframe.remove();
 }
}
