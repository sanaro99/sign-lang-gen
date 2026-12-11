/**
 * The overlay: a closed Shadow DOM panel with the avatar frame, status, the "Why this signing?"
 * panel and the audio consent dialog (Requirements 11, 12, 13). All text is set with textContent.
 */
import { avoidRects, constrainRect, defaultPlacement, MIN_HEIGHT, MIN_WIDTH } from '../core/geometry';
import type { Rect } from '../core/types';
import type { AudioDisclosure, ServicePlan } from './protocol';

export const PANEL_ASPECT=0.8;   // width / height: upper-body framing plus header and footer
/** Same wording as the service's motion handoff label (voice/motion.py LABEL). */
export const SIGNING_LABEL='Experimental machine signing, pending Deaf ASL review';

const css=`
:host{all:initial;font:12px/1.4 system-ui,sans-serif;color:#fff;color-scheme:dark}
*{box-sizing:border-box}[hidden]{display:none!important}
button,summary,input{font:12px/1.4 system-ui,sans-serif;color:#fff}
button{border:1px solid #6b8fb3;background:#163a5c;border-radius:6px;padding:6px 9px;cursor:pointer}
button:hover{background:#1f4d78}button:focus-visible,summary:focus-visible,input:focus-visible{outline:2px solid #8fd3ff;outline-offset:2px}
.panel{font:12px/1.4 system-ui,sans-serif;color:#fff;height:100%;display:flex;flex-direction:column;background:#0a2540;border:1px solid #3a6a96;border-radius:10px;overflow:hidden;box-shadow:0 5px 25px #0008}
header{display:flex;align-items:center;gap:6px;padding:5px 7px;background:#0e2d4d;flex:none}
.drag{flex:1;border:0;background:transparent;font-weight:650;text-align:left;touch-action:none}
.media{flex:1;min-height:0;position:relative;background:#132f4d}
footer{flex:none;padding:5px 9px;font-size:11px;max-height:45%;overflow:auto;background:#0a2540}
.label{color:#8fd3ff;font-weight:600}.status{color:#ffffff}.warn{color:#ffd27a}
details.why{margin-top:4px;border-top:1px solid #1d4268;padding-top:3px}details.why dl{margin:4px 0;display:grid;grid-template-columns:max-content 1fr;gap:2px 8px}
details.why dt{color:#b9d4ea}details.why dd{margin:0}
details.menu{position:relative}details.menu[open] .items{position:fixed;right:12px;top:52px;width:260px;background:#0e2d4d;padding:10px;border:1px solid #3a6a96;border-radius:8px;z-index:4}
.items button{display:block;width:100%;margin:5px 0}.items label{display:block;padding:5px 0}
.resize{position:absolute;right:0;bottom:0;width:22px;height:22px;padding:0;border-radius:7px 0 8px 0;touch-action:none}
.dialog{color:#fff;position:fixed;top:8vh;left:50%;transform:translateX(-50%);width:min(500px,92vw);max-height:84vh;overflow:auto;background:#0a2540;padding:20px;border:2px solid #8fd3ff;border-radius:12px;z-index:10;font:14px/1.5 system-ui}
.dialog h2{font-size:19px;margin:0 0 10px}.dialog ul{padding-left:20px}.dialog button{margin:6px 6px 0 0}
`;
const el=<K extends keyof HTMLElementTagNameMap>(tag:K,text?:string)=>{const n=document.createElement(tag);if(text)n.textContent=text;return n;};
function button(label:string,onClick:(e:MouseEvent)=>void,text=label){const b=el('button',text);b.type='button';b.setAttribute('aria-label',label);b.addEventListener('click',onClick);return b;}

export interface OverlayActions {
 enableToggled():void;
 off():void;
 allow(fingerprint:string):void;
 decline(fingerprint:string):void;
 withdraw():void;
 review():void;
 retry():void;
 keepRehearsal(on:boolean):void;
 showWhy(on:boolean):void;
 geometry(r:Rect):void;
 focusPlayer():void;
}

export class Overlay {
 toggleHost:HTMLElement|null=null;
 host:HTMLElement|null=null;
 media:HTMLElement|null=null;
 private toggleButton:HTMLButtonElement|null=null;
 private statusEl:HTMLElement|null=null;
 private live:HTMLElement|null=null;
 private retryButton:HTMLButtonElement|null=null;
 private why:HTMLDetailsElement|null=null;
 private whyList:HTMLElement|null=null;
 private dialog:HTMLElement|null=null;
 private summary:HTMLElement|null=null;
 private lines:HTMLElement|null=null;
 private keepBox:HTMLInputElement|null=null;
 private disclosure:AudioDisclosure|null=null;
 private announceTimer:ReturnType<typeof setTimeout>|null=null;
 rect:Rect|null=null;

 constructor(private readonly act:OverlayActions){}

 mountToggle(enabled:boolean){
  if(!this.toggleHost){
   this.toggleHost=el('div');this.toggleHost.setAttribute('data-slg-toggle','');
   this.toggleHost.style.cssText='all:initial;position:fixed;z-index:2147483646;left:20px;top:84px;display:block';
   const root=this.toggleHost.attachShadow({mode:'closed'});
   const s=el('style');s.textContent=css;root.append(s);
   this.toggleButton=button('Enable signing',()=>this.act.enableToggled());
   root.append(this.toggleButton);
   document.body.append(this.toggleHost);
  }
  const label=enabled?'Disable signing':'Enable signing';
  this.toggleButton!.textContent=label;this.toggleButton!.setAttribute('aria-label',label);
 }
 unmountToggle(){this.toggleHost?.remove();this.toggleHost=null;this.toggleButton=null;}

 mount(avatar:HTMLIFrameElement,opts:{showWhy:boolean;keepRehearsal:boolean}){
  if(this.host)return;
  this.host=el('div');this.host.setAttribute('data-slg-overlay','');
  this.host.style.cssText='all:initial;position:fixed;z-index:2147483646;display:block';
  const root=this.host.attachShadow({mode:'closed'});
  const s=el('style');s.textContent=css;root.append(s);
  const panel=el('section');panel.className='panel';panel.setAttribute('aria-label','Sign Lang Gen ASL overlay');
  const header=el('header');
  const drag=button('Move signing overlay',()=>{},'Sign Lang Gen · ASL');drag.className='drag';this.drag(drag,false);
  const menu=el('details');menu.className='menu';
  const sum=el('summary','Settings');sum.setAttribute('aria-label','Signing settings');
  const items=el('div');items.className='items';
  const keep=el('label');this.keepBox=el('input');this.keepBox.type='checkbox';this.keepBox.checked=opts.keepRehearsal;
  this.keepBox.addEventListener('change',()=>this.act.keepRehearsal(this.keepBox!.checked));
  keep.append(this.keepBox,' Keep rehearsal results (sign in sync on replay)');
  items.append(button('Review audio processing',()=>{menu.open=false;this.act.review();}),
   button('Withdraw audio consent',e=>{if(e.isTrusted){menu.open=false;this.act.withdraw();}}),keep);
  menu.append(sum,items);
  header.append(drag,menu,button('Turn signing off',()=>this.act.off(),'Off'));
  this.media=el('div');this.media.className='media';this.media.append(avatar);
  const footer=el('footer');
  const label=el('div',SIGNING_LABEL);label.className='label';
  this.statusEl=el('div');this.statusEl.className='status';
  this.live=el('div');this.live.setAttribute('role','status');this.live.setAttribute('aria-live','polite');
  this.live.style.cssText='position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)';
  this.retryButton=button('Retry connecting to the local service',()=>this.act.retry(),'Retry');this.retryButton.hidden=true;
  this.why=el('details');this.why.className='why';this.why.open=opts.showWhy;
  const whySum=el('summary','Why this signing?');this.why.append(whySum);
  this.whyList=el('dl');this.why.append(this.whyList);
  this.why.addEventListener('toggle',()=>this.act.showWhy(this.why!.open));
  footer.append(label,this.statusEl,this.live,this.retryButton,this.why);
  const resize=button('Resize signing overlay',()=>{},'↘');resize.className='resize';this.drag(resize,true);
  panel.append(header,this.media,footer,resize);
  this.dialog=el('section');this.dialog.className='dialog';this.dialog.setAttribute('role','dialog');
  this.dialog.setAttribute('aria-label','Audio processing consent');this.dialog.tabIndex=-1;this.dialog.hidden=true;
  this.summary=el('p');this.lines=el('ul');
  this.dialog.append(el('h2','Allow signing from this video’s audio?'),this.summary,this.lines,
   el('p','Locations are declared by the local configuration; the extension does not verify them. Nothing about the video or its audio is stored unless you turn on rehearsal results.'),
   button('Allow audio processing',e=>{if(e.isTrusted&&this.disclosure)this.act.allow(this.disclosure.fingerprint);},'Allow'),
   button('Decline audio processing',e=>{if(e.isTrusted&&this.disclosure)this.act.decline(this.disclosure.fingerprint);},'Decline'));
  root.append(panel,this.dialog);
  root.addEventListener('keydown',ev=>{
   const e=ev as KeyboardEvent;
   const d:Record<string,[number,number]>={ArrowLeft:[-10,0],ArrowRight:[10,0],ArrowUp:[0,-10],ArrowDown:[0,10]};
   const mv=d[e.key];
   if(e.shiftKey&&mv&&this.rect){e.preventDefault();e.stopPropagation();this.nudge(this.rect,mv[0],mv[1],e.ctrlKey);return;}
   if(e.key==='Escape'){e.preventDefault();e.stopPropagation();this.act.focusPlayer();}
  });
  document.body.append(this.host);
 }
 unmount(){
  if(this.announceTimer)clearTimeout(this.announceTimer);this.announceTimer=null;
  this.host?.remove();this.host=null;this.media=null;this.dialog=null;this.disclosure=null;
 }

 place(desired:Rect|null,layout:{player:Rect|null;controls:Rect|null;captions:Rect|null}){
  if(!this.host)return;
  const env={viewport:{width:innerWidth,height:innerHeight},avoid:avoidRects(layout.controls,layout.captions,layout.player),
   minW:MIN_WIDTH,minH:MIN_HEIGHT/PANEL_ASPECT*0.75,aspect:PANEL_ASPECT};
  const r=desired?constrainRect(desired,env).rect:layout.player?defaultPlacement({...layout.player,width:layout.player.width*0.75},env).rect
   :constrainRect({x:innerWidth-340,y:80,width:300,height:375},env).rect;
  this.rect=r;
  Object.assign(this.host.style,{left:r.x+'px',top:r.y+'px',width:r.width+'px',height:r.height+'px'});
 }

 status(text:string,opts:{warn?:boolean;retry?:boolean}={}){
  if(!this.statusEl)return;
  if(this.statusEl.textContent!==text){
   this.statusEl.textContent=text;
   if(!this.announceTimer)this.announceTimer=setTimeout(()=>{this.announceTimer=null;if(this.live)this.live.textContent=this.statusEl?.textContent??'';},500);
  }
  this.statusEl.className=opts.warn?'status warn':'status';
  this.retryButton!.hidden=!opts.retry;
 }

 explain(plan:ServicePlan,unknown:string[]){
  if(!this.whyList)return;
  const d=plan.delivery;
  const rows:[string,string][]=[['Heard',plan.english??''],['Gloss',plan.gloss??'']];
  if(d){
   rows.push(['Voice',`${d.voiceLevel}, speed ×${d.rateRatio.toFixed(2)}`]);
   rows.push(['Emphasis',d.emphasised.length?d.emphasised.join(', '):'none']);
   rows.push(['Feeling',`arousal ${d.arousal.toFixed(2)}, valence ${d.valence.toFixed(2)}`]);
   if(d.speaker)rows.push(['Speaker',d.speaker]);
  }
  const g=plan.plan?.grammar.map(x=>x.type.replace('_',' ')).join(', ');
  rows.push(['Face grammar',g||'none']);
  const omitted=plan.plan?.omitted.map(o=>o.gloss)??[];
  if(omitted.length)rows.push(['Dropped to keep up',omitted.join(' ')]);
  if(unknown.length)rows.push(['Avatar has no sign yet',unknown.join(' ')]);
  const m=plan.motion;
  if(m){
   const c=m.coverage;
   rows.push(['Motion',`${c['clip']??0} recorded, ${c['fingerspell']??0} fingerspelled, ${c['procedural']??0} hand-made, ${c['missing']??0} missing`]);
   const label=(id:string|null)=>m.referents.find(r=>r.id===id)?.label??id??'?';
   if(m.referents.length)rows.push(['Referents',m.referents.map(r=>`${r.label} at ${r.locus.yawDeg>0?'left':r.locus.yawDeg<0?'right':'centre'} ${Math.abs(r.locus.yawDeg)}°`).join('; ')]);
   const verbs=m.signs.filter(s=>s.direction).map(s=>`${s.gloss}: ${label(s.direction!.agent)} → ${label(s.direction!.recipient)} (${s.direction!.form}, from ${s.direction!.basis})`);
   if(verbs.length)rows.push(['Direction',verbs.join('; ')]);
   if(m.ambiguous.length)rows.push(['Left unresolved',m.ambiguous.map(a=>`"${a.word}": ${a.reason}`).join('; ')]);
   const approx=m.signs.flatMap(s=>s.notes.map(n=>`${s.raw}: ${n}`));
   if(approx.length)rows.push(['Approximations',approx.join('; ')]);
   rows.push(['SignIR',m.signir?.status??'not used']);
  }
  this.whyList.replaceChildren(...rows.flatMap(([k,v])=>[el('dt',k),el('dd',v)]));
 }

 showConsent(d:AudioDisclosure){
  if(!this.dialog)return;
  this.disclosure=d;
  this.summary!.textContent=d.summary;
  this.lines!.replaceChildren(...d.lines.map(l=>el('li',l)));
  this.dialog.hidden=false;
  queueMicrotask(()=>this.dialog?.focus());
 }
 hideConsent(){if(this.dialog)this.dialog.hidden=true;}

 fullscreen(){
  if(!this.host)return;
  const parent=document.fullscreenElement??document.body;
  try{if(this.host.parentElement!==parent)parent.append(this.host);}catch{}
 }

 private drag(handle:HTMLButtonElement,resize:boolean){
  handle.addEventListener('keydown',e=>{
   const d:Record<string,[number,number]>={ArrowLeft:[-10,0],ArrowRight:[10,0],ArrowUp:[0,-10],ArrowDown:[0,10]};
   const mv=d[e.key];if(!mv||!this.rect)return;
   e.preventDefault();e.stopPropagation();this.nudge(this.rect,mv[0],mv[1],resize||e.ctrlKey);
  });
  handle.addEventListener('pointerdown',e=>{
   if(e.button!==0||!this.rect)return;
   e.preventDefault();handle.setPointerCapture(e.pointerId);
   const start={...this.rect},x=e.clientX,y=e.clientY;
   const move=(ev:PointerEvent)=>this.nudge(start,ev.clientX-x,ev.clientY-y,resize);
   const done=()=>{handle.removeEventListener('pointermove',move);};
   handle.addEventListener('pointermove',move);
   handle.addEventListener('pointerup',done,{once:true});handle.addEventListener('pointercancel',done,{once:true});
  });
 }
 private nudge(r:Rect,dx:number,dy:number,resize:boolean){
  const w=resize?r.width+(dx||dy*PANEL_ASPECT):r.width;
  this.act.geometry(resize?{...r,width:w,height:w/PANEL_ASPECT}:{...r,x:r.x+dx,y:r.y+dy});
 }
}
