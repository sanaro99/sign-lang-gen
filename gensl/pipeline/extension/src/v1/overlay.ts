/**
 * The signing window over the video (Requirements 11, 12, 13), in a closed Shadow DOM. All text is set
 * with textContent.
 *
 * Two looks:
 * - **Compact** (the normal look while the video plays): only the signer shows. Everything around
 *   him is see-through and lets clicks through to the video. A small note appears under him only
 *   when there is something to know (translating, a problem). Drag him anywhere to move him; click
 *   him to open the window.
 * - **Open**: the same spot and size, with a panel behind him, a wide bar on top to drag, settings,
 *   status, "Why this signing?" and resize handles on all four corners. Click him again, press
 *   "Hide", Escape, or click elsewhere to go back to compact. It also closes by itself a few seconds
 *   after the pointer leaves while the video plays.
 */
import { constrainRect, MIN_WIDTH } from '../core/geometry';
import type { Rect } from '../core/types';
import { anchorFromRect, cleanBounds, DEFAULT_BOUNDS, defaultAnchor, rectFromAnchor, resized, resizeFromCorner, snapToPlayer,
 type Anchor, type Bounds, type Corner, type SizeName } from './placement';
import type { AudioDisclosure, ServicePlan } from './protocol';
import type { Backdrop } from './settings';
import { DEFAULT_VIEW, turned, zoomed, type View } from './view';

export const PANEL_ASPECT=0.8;   // width / height: upper-body framing
/** Same wording as the service's motion handoff label (voice/motion.py LABEL). */
export const SIGNING_LABEL='Experimental machine signing, pending Deaf ASL review';
/** The open window goes back to compact this long after the pointer leaves, while the video plays. */
export const AUTO_HIDE_MS=4000;
const DRAG_START_PX=5;
/** What the signer (the area over him) says and does, with only him showing and in the open window. */
const HIT_TITLE={compact:'Drag to move · click for options',open:'Drag to turn the 3D view · scroll to zoom · click to close'};
const HIT_LABEL={compact:'ASL signer. Drag to move. Press Enter for options; Shift and arrow keys move it.',
 open:'ASL signer. Drag to turn the 3D view, scroll to zoom. Press Enter to close the window; Alt and arrow keys turn the view, Alt and plus or minus zoom.'};

/** How the status reads: normal (nothing shown under the signer), working (translating, loading), a note, or a problem. */
export type StatusTone='live'|'busy'|'warn'|'note';

const css=`
:host{all:initial;font:12px/1.4 system-ui,sans-serif;color:#fff;color-scheme:dark}
*{box-sizing:border-box}[hidden]{display:none!important}
button,summary,input{font:12px/1.4 system-ui,sans-serif;color:#fff}
button{border:1px solid #6b8fb3;background:#163a5c;border-radius:6px;padding:5px 9px;cursor:pointer}
button:hover{background:#1f4d78}button:focus-visible,summary:focus-visible,input:focus-visible{outline:2px solid #8fd3ff;outline-offset:2px}
.panel{font:12px/1.4 system-ui,sans-serif;color:#fff;position:relative;width:100%;height:100%;border-radius:12px;pointer-events:none;transition:background-color .18s,box-shadow .18s,border-color .18s;border:1px solid transparent}
.media{position:absolute;inset:0;border-radius:12px;overflow:hidden;pointer-events:none}
.media iframe{pointer-events:none}
/* Only the signer: his body fades out at the bottom edge instead of stopping at a hard line. */
.panel[data-backdrop=clear] .media{border-radius:0;-webkit-mask-image:linear-gradient(#000 78%,#0000 100%);mask-image:linear-gradient(#000 78%,#0000 100%)}
.panel.open[data-backdrop=clear] .media{-webkit-mask-image:none;mask-image:none}
.panel[data-backdrop=soft] .media{background:radial-gradient(60% 70% at 50% 62%,#081c33cc 0%,#081c3388 55%,#081c3300 100%)}
.panel[data-backdrop=solid] .media{background:#132f4d}
.panel.open{background:#0a2540e6;border-color:#3a6a96;box-shadow:0 6px 28px #000a;pointer-events:auto}
.hit{position:absolute;pointer-events:auto;background:transparent;border:0;padding:0;border-radius:44% 44% 10px 10px;cursor:grab;touch-action:none}
.hit:hover,.hit:focus-visible{background:transparent;box-shadow:0 0 0 2px #8fd3ff88,0 0 18px #8fd3ff44}
.hit.dragging{cursor:grabbing;box-shadow:0 0 0 2px #8fd3ffcc}
.panel.open .hit{cursor:grab}.hit.turning{cursor:grabbing}
header{position:absolute;left:0;right:0;top:0;display:flex;align-items:center;gap:6px;padding:5px 6px;background:#0e2d4df2;border-radius:12px 12px 0 0;z-index:4}
.grip{flex:1;min-width:0;display:flex;align-items:center;gap:6px;border:0;background:transparent;font-weight:650;text-align:left;cursor:grab;touch-action:none;padding:6px 4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.grip:hover{background:#ffffff14}.grip::before{content:'';flex:none;width:10px;height:14px;background:radial-gradient(circle,#b9d4ea 1.2px,transparent 1.6px) 0 0/5px 5px}
footer{position:absolute;left:0;right:0;bottom:0;padding:6px 9px 8px;font-size:11px;max-height:48%;overflow:auto;background:#0a2540f2;border-radius:0 0 12px 12px;z-index:2}
.label{color:#8fd3ff;font-weight:600}.status{color:#fff}.warn{color:#ffd27a}
details.why{margin-top:4px;border-top:1px solid #1d4268;padding-top:3px}details.why dl{margin:4px 0;display:grid;grid-template-columns:max-content 1fr;gap:2px 8px}
details.why dt{color:#b9d4ea}details.why dd{margin:0;overflow-wrap:anywhere}
details.menu{position:relative}
details.menu[open] .items{position:absolute;right:0;top:calc(100% + 6px);width:250px;background:#0e2d4d;padding:10px;border:1px solid #3a6a96;border-radius:8px;z-index:5;box-shadow:0 6px 20px #0009}
details.menu summary{list-style:none;border:1px solid #6b8fb3;background:#163a5c;border-radius:6px;padding:5px 9px;cursor:pointer}
details.menu summary::-webkit-details-marker{display:none}
.items>button{display:block;width:100%;margin:5px 0;text-align:left}.items label{display:block;padding:4px 0}
.items .row{display:flex;gap:4px;margin:3px 0 7px}.items .row button{flex:1;padding:4px 0;text-align:center}
.items .row button[aria-pressed=true]{background:#8fd3ff;color:#0a2540;border-color:#8fd3ff;font-weight:650}
.items .h{color:#b9d4ea;margin-top:6px}
.corner{position:absolute;width:18px;height:18px;padding:0;border-radius:4px;background:#163a5c;border:2px solid #8fd3ff;z-index:3;touch-action:none}
.corner.nw{left:-6px;top:-6px;cursor:nwse-resize}.corner.ne{right:-6px;top:-6px;cursor:nesw-resize}
.corner.sw{left:-6px;bottom:-6px;cursor:nesw-resize}.corner.se{right:-6px;bottom:-6px;cursor:nwse-resize}
.under{position:absolute;left:50%;bottom:8px;transform:translateX(-50%);display:flex;flex-direction:column;align-items:center;gap:4px;max-width:94%;pointer-events:none;z-index:1}
.prog{width:120px;max-width:80%;height:3px;border-radius:2px;background:#ffffff33;overflow:hidden}.prog i{display:block;height:100%;background:#8fd3ff;transition:width .4s}
.gloss{font:600 13px/1.3 system-ui,sans-serif;letter-spacing:.05em;background:#000000b8;padding:3px 9px;border-radius:5px;text-align:center}
.pill{display:flex;align-items:center;gap:6px;background:#0a2540e0;border:1px solid #3a6a96;border-radius:999px;padding:3px 10px;font-size:11.5px;pointer-events:auto;white-space:nowrap;max-width:100%;overflow:hidden;text-overflow:ellipsis}
.pill.warn{border-color:#ffb020;color:#ffd27a}.pill button{padding:1px 8px;border-radius:999px}
.dots{display:inline-flex;gap:3px}.dots i{width:5px;height:5px;border-radius:50%;background:#8fd3ff;animation:b 1.1s infinite ease-in-out}
.dots i:nth-child(2){animation-delay:.15s}.dots i:nth-child(3){animation-delay:.3s}
@keyframes b{0%,80%,100%{opacity:.25;transform:translateY(0)}40%{opacity:1;transform:translateY(-2px)}}
@media (prefers-reduced-motion:reduce){.dots i{animation:none}.panel{transition:none}}
.panel.open .under{display:none}
.dialog{color:#fff;position:fixed;top:8vh;left:50%;transform:translateX(-50%);width:min(500px,92vw);max-height:84vh;overflow:auto;background:#0a2540;padding:20px;border:2px solid #8fd3ff;border-radius:12px;z-index:10;font:14px/1.5 system-ui;pointer-events:auto}
.dialog h2{font-size:19px;margin:0 0 10px}.dialog ul{padding-left:20px}.dialog button{margin:6px 6px 0 0}
.toggle{pointer-events:auto;font:13px/1.4 system-ui,sans-serif;color:#fff}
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
 /** The window was moved or resized by the person. `anchor` is null when no player was found. */
 moved(anchor:Anchor|null,rect:Rect):void;
 size(size:SizeName):void;
 backdrop(b:Backdrop):void;
 showGloss(on:boolean):void;
 /** The person turned or zoomed the 3D view (open window: drag on the signer, scroll, Alt + arrows). */
 view(v:View,done:boolean):void;
 focusPlayer():void;
}
export interface Layout {player:Rect|null; controls:Rect|null}
export interface OverlayOptions {showWhy:boolean; keepRehearsal:boolean; size:SizeName; backdrop:Backdrop; showGloss:boolean;
 anchor:Anchor|null; geometry:Rect|null; view?:View}

export class Overlay {
 toggleHost:HTMLElement|null=null;
 host:HTMLElement|null=null;
 media:HTMLElement|null=null;
 rect:Rect|null=null;
 anchor:Anchor|null=null;
 isOpen=false;
 private toggleButton:HTMLButtonElement|null=null;
 private panel:HTMLElement|null=null;
 private hit:HTMLButtonElement|null=null;
 private statusEl:HTMLElement|null=null;
 private pill:HTMLElement|null=null;
 private pillText:HTMLElement|null=null;
 private pillDots:HTMLElement|null=null;
 private pillRetry:HTMLButtonElement|null=null;
 private glossEl:HTMLElement|null=null;
 private progEl:HTMLElement|null=null;
 private live:HTMLElement|null=null;
 private retryButton:HTMLButtonElement|null=null;
 private why:HTMLDetailsElement|null=null;
 private whyList:HTMLElement|null=null;
 private menu:HTMLDetailsElement|null=null;
 private dialog:HTMLElement|null=null;
 private summary:HTMLElement|null=null;
 private lines:HTMLElement|null=null;
 private keepBox:HTMLInputElement|null=null;
 private glossBox:HTMLInputElement|null=null;
 private sizeRow:HTMLElement|null=null;
 private backdropRow:HTMLElement|null=null;
 private disclosure:AudioDisclosure|null=null;
 private announceTimer:ReturnType<typeof setTimeout>|null=null;
 private hideTimer:ReturnType<typeof setTimeout>|null=null;
 private hovered=false;
 private playing=false;
 private dragging=false;
 private lastLayout:Layout={player:null,controls:null};
 private size:SizeName='medium';
 private showGlossOn=false;
 private geometry:Rect|null=null;
 private viewNow:View=DEFAULT_VIEW;
 private viewSaveTimer:ReturnType<typeof setTimeout>|null=null;
 private outside=(e:PointerEvent)=>{if(this.isOpen&&this.host&&!e.composedPath().includes(this.host))this.setOpen(false);};

 constructor(private readonly act:OverlayActions){}

 // ------------------------------------------------------------ fallback button (no YouTube player bar)
 mountToggle(enabled:boolean){
  if(!this.toggleHost){
   this.toggleHost=el('div');this.toggleHost.setAttribute('data-slg-toggle','');
   this.toggleHost.style.cssText='all:initial;position:fixed;z-index:2147483646;left:20px;top:84px;display:block';
   const root=this.toggleHost.attachShadow({mode:'closed'});
   const s=el('style');s.textContent=css;root.append(s);
   this.toggleButton=button('Turn on ASL signing',()=>this.act.enableToggled());this.toggleButton.className='toggle';
   root.append(this.toggleButton);
   document.body.append(this.toggleHost);
  }
  const label=enabled?'Turn off ASL signing':'Turn on ASL signing';
  this.toggleButton!.textContent=enabled?'ASL signing: on':'ASL signing: off';this.toggleButton!.setAttribute('aria-label',label);
 }
 unmountToggle(){this.toggleHost?.remove();this.toggleHost=null;this.toggleButton=null;}

 // ------------------------------------------------------------ the window
 mount(avatar:HTMLIFrameElement,opts:OverlayOptions){
  if(this.host)return;
  this.size=opts.size;this.anchor=opts.anchor;this.geometry=opts.geometry;this.showGlossOn=opts.showGloss;this.viewNow=opts.view??DEFAULT_VIEW;
  this.host=el('div');this.host.setAttribute('data-slg-overlay','');
  this.host.style.cssText='all:initial;position:fixed;z-index:2147483646;display:block;pointer-events:none';
  const root=this.host.attachShadow({mode:'closed'});
  const s=el('style');s.textContent=css;root.append(s);
  const panel=el('section');panel.className='panel';panel.setAttribute('aria-label','ASL signing window. '+SIGNING_LABEL);
  panel.dataset['backdrop']=opts.backdrop;
  this.panel=panel;

  this.media=el('div');this.media.className='media';this.media.append(avatar);

  // The signer himself: click (or Enter) opens or closes the window. Dragging him moves the window; in the open
  // window it turns the 3D view instead (the bar on top still moves it), and the wheel zooms.
  this.hit=button(HIT_LABEL.compact,e=>{
   if(this.dragging)return;   // the click that ends a drag
   e.stopPropagation();this.setOpen(!this.isOpen);
  },'');
  this.hit.className='hit';this.hit.title=HIT_TITLE.compact;
  this.bounds(DEFAULT_BOUNDS);
  this.dragMove(this.hit,()=>this.isOpen);
  this.hit.addEventListener('wheel',e=>{
   if(!this.isOpen)return;    // only Bruce on the video: the wheel scrolls the page as usual
   e.preventDefault();e.stopPropagation();this.setView(zoomed(this.viewNow,e.deltaY),false);
  },{passive:false});

  // Open-only controls, on top of the same area so the signer never moves when they appear.
  const header=el('header');
  const grip=button('Move the signing window',()=>{},'ASL signing');grip.className='grip';grip.title='Drag to move';
  this.dragMove(grip);
  this.menu=el('details');this.menu.className='menu';
  const sum=el('summary','Settings');sum.setAttribute('aria-label','Signing settings');
  const items=el('div');items.className='items';
  this.sizeRow=el('div');this.sizeRow.className='row';
  for(const [n,label] of [['small','S'],['medium','M'],['large','L']] as [SizeName,string][]){
   const b=button(`Size: ${n}`,()=>{this.setSize(n);this.act.size(n);},label);b.dataset['v']=n;this.sizeRow.append(b);
  }
  this.backdropRow=el('div');this.backdropRow.className='row';
  for(const [n,label] of [['clear','None'],['soft','Shade'],['solid','Panel']] as [Backdrop,string][]){
   const b=button(`Behind the signer: ${label}`,()=>{this.setBackdrop(n);this.act.backdrop(n);},label);b.dataset['v']=n;this.backdropRow.append(b);
  }
  const keep=el('label');this.keepBox=el('input');this.keepBox.type='checkbox';this.keepBox.checked=opts.keepRehearsal;
  this.keepBox.addEventListener('change',()=>this.act.keepRehearsal(this.keepBox!.checked));
  keep.append(this.keepBox,' Keep rehearsal results (sign in sync on replay)');
  const glossLabel=el('label');this.glossBox=el('input');this.glossBox.type='checkbox';this.glossBox.setAttribute('aria-label','Show the gloss under the signer');this.glossBox.checked=opts.showGloss;
  this.glossBox.addEventListener('change',()=>{this.showGlossOn=this.glossBox!.checked;if(!this.showGlossOn)this.gloss(null);this.act.showGloss(this.showGlossOn);});
  glossLabel.append(this.glossBox,' Show the gloss under the signer');
  items.append(el('div','Size'),this.sizeRow,el('div','Behind the signer'),this.backdropRow,glossLabel,keep,
   button('Put the window back in the corner',()=>{this.menu!.open=false;this.reset();}),
   button('Reset the 3D view (front, normal zoom)',()=>{this.menu!.open=false;this.setView(DEFAULT_VIEW,true);},'Reset the 3D view'),
   button('Review audio processing',()=>{this.menu!.open=false;this.act.review();}),
   button('Withdraw audio consent',e=>{if(e.isTrusted){this.menu!.open=false;this.act.withdraw();}}));
  for(const h of [items.children[0],items.children[2]])(h as HTMLElement).className='h';
  this.menu.append(sum,items);
  header.append(grip,this.menu,button('Hide the window, show only the signer',()=>this.setOpen(false),'Hide'),
   button('Turn ASL signing off',()=>this.act.off(),'Off'));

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
  footer.append(label,this.statusEl,this.retryButton,this.why);

  // Compact-only: the note and gloss line under the signer.
  const under=el('div');under.className='under';
  this.glossEl=el('div');this.glossEl.className='gloss';this.glossEl.hidden=true;
  this.pill=el('div');this.pill.className='pill';this.pill.hidden=true;
  this.pillDots=el('span');this.pillDots.className='dots';this.pillDots.append(el('i'),el('i'),el('i'));
  this.pillText=el('span');
  this.pillRetry=button('Retry connecting to the local service',e=>{e.stopPropagation();this.act.retry();},'Retry');this.pillRetry.hidden=true;
  this.pill.append(this.pillDots,this.pillText,this.pillRetry);
  this.progEl=el('div');this.progEl.className='prog';this.progEl.hidden=true;this.progEl.append(el('i'));
  this.progEl.setAttribute('role','progressbar');this.progEl.setAttribute('aria-label','Signing prepared for this video');
  under.append(this.glossEl,this.pill,this.progEl);

  const corners=(['nw','ne','sw','se'] as Corner[]).map(c=>{
   const b=button(`Resize the signing window from the ${c} corner`,()=>{},'');b.className='corner '+c;b.title='Drag to resize';this.dragResize(b,c);return b;
  });
  header.hidden=footer.hidden=true;for(const c of corners)c.hidden=true;
  panel.append(this.media,under,this.hit,header,footer,...corners);
  panel.addEventListener('pointerenter',()=>{this.hovered=true;this.clearHide();});
  panel.addEventListener('pointerleave',()=>{this.hovered=false;this.scheduleHide();});
  this.menu.addEventListener('toggle',()=>{if(this.menu!.open)this.clearHide();else this.scheduleHide();});

  this.dialog=el('section');this.dialog.className='dialog';this.dialog.setAttribute('role','dialog');
  this.dialog.setAttribute('aria-label','Audio processing consent');this.dialog.tabIndex=-1;this.dialog.hidden=true;
  this.summary=el('p');this.lines=el('ul');
  this.dialog.append(el('h2','Allow signing from this video’s audio?'),this.summary,this.lines,
   el('p','Locations are declared by the local configuration; the extension does not verify them. Nothing about the video or its audio is stored unless you turn on rehearsal results.'),
   button('Allow audio processing',e=>{if(e.isTrusted&&this.disclosure)this.act.allow(this.disclosure.fingerprint);},'Allow'),
   button('Decline audio processing',e=>{if(e.isTrusted&&this.disclosure)this.act.decline(this.disclosure.fingerprint);},'Decline'));
  root.append(panel,this.live,this.dialog);
  root.addEventListener('keydown',ev=>{
   const e=ev as KeyboardEvent;
   const d:Record<string,[number,number]>={ArrowLeft:[-10,0],ArrowRight:[10,0],ArrowUp:[0,-10],ArrowDown:[0,10]};
   const mv=d[e.key];
   if(e.altKey&&!e.shiftKey&&this.isOpen&&(mv||e.key==='='||e.key==='+'||e.key==='-')){e.preventDefault();e.stopPropagation();
    this.setView(mv?turned(this.viewNow,mv[0]*-2,mv[1]*-2):zoomed(this.viewNow,e.key==='-'?120:-120),true);return;}
   if(e.shiftKey&&mv&&this.rect){e.preventDefault();e.stopPropagation();
    this.commit(e.ctrlKey?resizeFromCorner(this.rect,'se',mv[0]||mv[1],0,PANEL_ASPECT,MIN_WIDTH):{...this.rect,x:this.rect.x+mv[0],y:this.rect.y+mv[1]});return;}
   if(e.key==='Escape'){e.preventDefault();e.stopPropagation();if(this.menu?.open)this.menu.open=false;else if(this.isOpen)this.setOpen(false);else this.act.focusPlayer();}
  });
  this.setSize(opts.size);this.setBackdrop(opts.backdrop);
  document.body.append(this.host);
  document.addEventListener('pointerdown',this.outside,true);
 }
 unmount(){
  if(this.announceTimer)clearTimeout(this.announceTimer);this.announceTimer=null;
  if(this.viewSaveTimer)clearTimeout(this.viewSaveTimer);this.viewSaveTimer=null;
  this.clearHide();
  document.removeEventListener('pointerdown',this.outside,true);
  this.host?.remove();this.host=null;this.media=null;this.dialog=null;this.disclosure=null;this.panel=null;this.isOpen=false;
 }

 /** Open the full window, or go back to only the signer. */
 setOpen(open:boolean){
  if(!this.panel)return;
  this.isOpen=open;
  this.panel.classList.toggle('open',open);
  if(this.hit){const k=open?'open':'compact';this.hit.title=HIT_TITLE[k];this.hit.setAttribute('aria-label',HIT_LABEL[k]);}
  for(const n of this.panel.querySelectorAll<HTMLElement>(':scope>header,:scope>footer,:scope>.corner'))n.hidden=!open;
  if(!open&&this.menu)this.menu.open=false;
  this.clearHide();
  if(open)this.scheduleHide();
 }
 /** The video is playing (the open window then hides by itself after a while). */
 setPlaying(playing:boolean){
  if(playing===this.playing)return;      // called on every tick: the timer that hides the window must not start over
  this.playing=playing;if(playing)this.scheduleHide();else this.clearHide();
 }
 private scheduleHide(){
  this.clearHide();
  if(!this.isOpen||!this.playing||this.hovered||this.menu?.open||(this.dialog&&!this.dialog.hidden))return;
  this.hideTimer=setTimeout(()=>{this.hideTimer=null;if(this.isOpen&&this.playing&&!this.hovered&&!this.menu?.open)this.setOpen(false);},AUTO_HIDE_MS);
 }
 private clearHide(){if(this.hideTimer)clearTimeout(this.hideTimer);this.hideTimer=null;}

 /** Turn or zoom the 3D view; `done` saves it (a drag saves when it ends, the wheel shortly after it stops). */
 private setView(v:View,done:boolean){
  this.viewNow=v;this.act.view(v,false);
  if(this.viewSaveTimer)clearTimeout(this.viewSaveTimer);
  this.viewSaveTimer=setTimeout(()=>{this.viewSaveTimer=null;this.act.view(this.viewNow,true);},done?0:400);
 }

 /** Where the character is inside the window (fractions), as the avatar page reports it. */
 bounds(raw:unknown){
  const b:Bounds|null=cleanBounds(raw);if(!b||!this.hit)return;
  Object.assign(this.hit.style,{left:b.x*100+'%',top:b.y*100+'%',width:b.w*100+'%',height:b.h*100+'%'});
 }

 setSize(size:SizeName){
  this.size=size;
  for(const b of this.sizeRow?.children??[])(b as HTMLElement).setAttribute('aria-pressed',String((b as HTMLElement).dataset['v']===size));
  const p=this.lastLayout.player;
  if(p&&this.anchor){this.anchor=resized(this.anchor,p,PANEL_ASPECT,size);this.place(this.lastLayout);this.act.moved(this.anchor,this.rect!);}
 }
 setBackdrop(b:Backdrop){
  if(this.panel)this.panel.dataset['backdrop']=b;
  for(const x of this.backdropRow?.children??[])(x as HTMLElement).setAttribute('aria-pressed',String((x as HTMLElement).dataset['v']===b));
 }
 private reset(){
  this.anchor=null;this.geometry=null;this.place(this.lastLayout);
  if(this.rect)this.act.moved(this.anchor,this.rect);
 }

 /** Puts the window at its remembered spot relative to the player, kept clear of the controls bar. */
 place(layout:Layout){
  this.lastLayout=layout;
  if(!this.host||this.dragging)return;
  const p=layout.player;
  if(p&&!this.anchor)this.anchor=defaultAnchor(p,layout.controls,PANEL_ASPECT,this.size);
  const desired=p&&this.anchor?rectFromAnchor(this.anchor,p,PANEL_ASPECT):this.geometry??{x:innerWidth-340,y:80,width:300,height:375};
  this.show(this.constrain(desired));
 }
 private constrain(r:Rect):Rect{
  const c=this.lastLayout.controls;
  return constrainRect(r,{viewport:{width:innerWidth,height:innerHeight},avoid:c?[c]:[],minW:MIN_WIDTH,minH:MIN_WIDTH/PANEL_ASPECT,aspect:PANEL_ASPECT}).rect;
 }
 private show(r:Rect){
  this.rect=r;
  if(this.host)Object.assign(this.host.style,{left:r.x+'px',top:r.y+'px',width:r.width+'px',height:r.height+'px'});
 }
 /** A move or resize by the person: snap, keep clear of the controls, remember relative to the player. */
 private commit(r:Rect,snap=false){
  const p=this.lastLayout.player;
  const placed=this.constrain(snap&&p?snapToPlayer(r,p,this.lastLayout.controls):r);
  this.show(placed);
  this.anchor=p?anchorFromRect(placed,p):null;
  if(!p)this.geometry=placed;
  this.act.moved(this.anchor,placed);
 }

 // ------------------------------------------------------------ status
 status(text:string,opts:{tone?:StatusTone;retry?:boolean}={}){
  if(!this.statusEl)return;
  const tone=opts.tone??'live';
  if(this.statusEl.textContent!==text){
   this.statusEl.textContent=text;
   if(!this.announceTimer)this.announceTimer=setTimeout(()=>{this.announceTimer=null;if(this.live)this.live.textContent=this.statusEl?.textContent??'';},500);
  }
  this.statusEl.className=tone==='warn'?'status warn':'status';
  this.retryButton!.hidden=!opts.retry;
  // Under the signer, say something only when there is something to know.
  const showPill=tone!=='live'||!!opts.retry;
  this.pill!.hidden=!showPill;
  this.pill!.className=tone==='warn'?'pill warn':'pill';
  this.pillDots!.hidden=tone!=='busy';
  this.pillText!.textContent=text;
  this.pillRetry!.hidden=!opts.retry;
 }
 /** How much of the video's signing is prepared (0..1), as a thin bar under the note; null hides it. */
 progress(fraction:number|null){
  if(!this.progEl)return;
  this.progEl.hidden=fraction===null;
  if(fraction!==null){
   const pct=Math.round(Math.max(0,Math.min(1,fraction))*100);
   (this.progEl.firstElementChild as HTMLElement).style.width=pct+'%';
   this.progEl.setAttribute('aria-valuenow',String(pct));
  }
 }
 /** The gloss being signed, under the signer (when that setting is on). Null clears it. */
 gloss(text:string|null){
  if(!this.glossEl)return;
  this.glossEl.hidden=!this.showGlossOn||!text;
  this.glossEl.textContent=text??'';
 }

 explain(plan:ServicePlan,unknown:string[],lagMs:number|null=null){
  if(!this.whyList)return;
  const d=plan.delivery;
  const rows:[string,string][]=[['Heard',plan.english??''],['Gloss',plan.gloss??'']];
  if(lagMs!==null)rows.push(['Delay',`signed ${(lagMs/1000).toFixed(1)} s after it was said`]);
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
  this.clearHide();
  queueMicrotask(()=>this.dialog?.focus());
 }
 hideConsent(){if(this.dialog)this.dialog.hidden=true;}

 /**
  * In full screen only the full-screen element is drawn, so the window has to be inside it. Moving an element the
  * usual way (append) makes the browser load its iframe again: the avatar vanished for a few seconds and the sentence
  * it was signing was never reported as finished. moveBefore (Chrome 133) moves it without that.
  */
 fullscreen(){
  const host=this.host,full=document.fullscreenElement;
  if(!host||(full?full.contains(host):host.parentElement===document.body))return;
  const parent=(full??document.body) as Element&{moveBefore?:(node:Node,before:Node|null)=>void};
  try{
   if(parent.moveBefore)parent.moveBefore(host,null);else parent.append(host);
  }catch{try{parent.append(host);}catch{}}
 }

 // ------------------------------------------------------------ pointer
 /** Dragging `handle` moves the window (or turns the 3D view while `turns()`). A press without movement stays a click. */
 private dragMove(handle:HTMLButtonElement,turns:()=>boolean=()=>false){
  handle.addEventListener('pointerdown',e=>{
   if(e.button!==0||!this.rect)return;
   e.preventDefault();e.stopPropagation();handle.setPointerCapture(e.pointerId);
   this.dragging=false;   // a new press: an earlier drag cannot still be running
   const start={...this.rect},x=e.clientX,y=e.clientY,turning=turns(),startView=this.viewNow;
   let moved=false,ended=false;
   const move=(ev:PointerEvent)=>{
    const dx=ev.clientX-x,dy=ev.clientY-y;
    if(!moved&&Math.hypot(dx,dy)<DRAG_START_PX)return;
    if(!moved){moved=true;this.dragging=true;handle.classList.add(turning?'turning':'dragging');}
    if(turning)this.setView(turned(startView,dx,dy),false);
    else this.show(this.constrain({...start,x:start.x+dx,y:start.y+dy}));
   };
   const done=()=>{
    if(ended)return;ended=true;
    handle.removeEventListener('pointermove',move);handle.removeEventListener('lostpointercapture',done);
    handle.removeEventListener('pointerup',done);handle.removeEventListener('pointercancel',done);
    handle.classList.remove('dragging','turning');
    if(moved&&turning)this.setView(this.viewNow,true);
    else if(moved&&this.rect)this.commit(this.rect,true);
    // the click event that follows a drag must not open or close the window
    setTimeout(()=>{this.dragging=false;},0);
   };
   handle.addEventListener('pointermove',move);
   // Losing the pointer (the page moved the window, a tab switch) also ends the drag, so it never sticks.
   handle.addEventListener('pointerup',done);handle.addEventListener('pointercancel',done);handle.addEventListener('lostpointercapture',done);
  });
 }
 private dragResize(handle:HTMLButtonElement,corner:Corner){
  handle.addEventListener('keydown',e=>{
   const d:Record<string,number>={ArrowLeft:-10,ArrowRight:10,ArrowUp:-10,ArrowDown:10};
   const v=d[e.key];if(v===undefined||!this.rect)return;
   e.preventDefault();e.stopPropagation();
   this.commit(resizeFromCorner(this.rect,'se',v,0,PANEL_ASPECT,MIN_WIDTH));
  });
  handle.addEventListener('pointerdown',e=>{
   if(e.button!==0||!this.rect)return;
   e.preventDefault();e.stopPropagation();handle.setPointerCapture(e.pointerId);
   const start={...this.rect},x=e.clientX,y=e.clientY;
   this.dragging=true;
   const maxW=Math.min(innerWidth,innerHeight*PANEL_ASPECT);
   const move=(ev:PointerEvent)=>this.show(resizeFromCorner(start,corner,ev.clientX-x,ev.clientY-y,PANEL_ASPECT,MIN_WIDTH,maxW));
   const done=()=>{handle.removeEventListener('pointermove',move);this.dragging=false;if(this.rect)this.commit(this.rect);};
   handle.addEventListener('pointermove',move);
   handle.addEventListener('pointerup',done,{once:true});handle.addEventListener('pointercancel',done,{once:true});
  });
 }
}
