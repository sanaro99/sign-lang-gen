/**
 * The "ASL" button in YouTube's own player bar, next to the captions (CC) button, so signing is
 * turned on the same way as captions. It is a light-DOM `ytp-button` so it takes YouTube's own size,
 * spacing and hover. A small dot on it shows what signing is doing.
 *
 * YouTube rebuilds its controls now and then; `ensure()` is called on a timer and puts the button
 * back when it has gone. When no player bar is found, `ensure()` returns false and the caller shows
 * its floating fallback button instead.
 */
import { SIGNING_LABEL } from './overlay';

/** What the dot on the button shows. */
export type Tone='off'|'idle'|'live'|'busy'|'warn';

const STYLE_ID='slg-asl-button-style';
const CSS=`
.slg-asl-btn{position:relative;display:inline-flex!important;align-items:center;justify-content:center;vertical-align:top;opacity:.9}
.slg-asl-btn:hover{opacity:1}
.slg-asl-btn svg{width:100%;height:100%;pointer-events:none}
.slg-asl-btn .slg-bar{position:absolute;left:28%;right:28%;bottom:22%;height:3px;border-radius:2px;background:#f03;transform:scaleX(0);transition:transform .15s}
.slg-asl-btn[aria-pressed="true"] .slg-bar{transform:scaleX(1)}
.slg-asl-btn[data-progress] .slg-bar{background:#8fd3ff;transform:scaleX(var(--slg-progress,0));transform-origin:left;transition:transform .4s}
.slg-asl-btn[data-progress] .slg-track{position:absolute;left:28%;right:28%;bottom:22%;height:3px;border-radius:2px;background:#ffffff40}
.slg-asl-btn .slg-dot{position:absolute;top:24%;right:16%;width:7px;height:7px;border-radius:50%;box-shadow:0 0 0 1.5px #0009;display:none}
.slg-asl-btn[data-tone="live"] .slg-dot{display:block;background:#3ddc84}
.slg-asl-btn[data-tone="busy"] .slg-dot{display:block;background:#8fd3ff;animation:slg-pulse 1s ease-in-out infinite}
.slg-asl-btn[data-tone="warn"] .slg-dot{display:block;background:#ffb020}
.slg-asl-btn[data-tone="idle"] .slg-dot{display:block;background:#c8d3de}
@keyframes slg-pulse{50%{opacity:.25}}
@media (prefers-reduced-motion:reduce){.slg-asl-btn .slg-dot{animation:none!important}}
`;
// Same shape as YouTube's CC icon (a rounded box with letters), reading "ASL".
const ICON=`<svg viewBox="0 0 36 36" aria-hidden="true" focusable="false">
<rect x="6" y="10.5" width="24" height="15" rx="2.5" fill="none" stroke="#fff" stroke-width="2"/>
<text x="18" y="21.6" text-anchor="middle" fill="#fff" font-family="Roboto,Arial,sans-serif" font-size="8.6" font-weight="700" letter-spacing=".3">ASL</text>
</svg>`;

export class PlayerButton {
 el:HTMLButtonElement|null=null;
 private on=false;
 private tone:Tone='off';
 private detail='';
 private progress:number|null=null;

 constructor(private readonly toggled:()=>void){}

 /** Puts the button in the player bar if it is not there. False when there is no player bar. */
 ensure():boolean{
  const bar=document.querySelector<HTMLElement>('#movie_player .ytp-right-controls');
  if(!bar)return false;
  if(this.el&&bar.contains(this.el))return true;
  this.el?.remove();
  if(!document.getElementById(STYLE_ID)){
   const s=document.createElement('style');s.id=STYLE_ID;s.textContent=CSS;(document.head??document.documentElement).append(s);
  }
  const b=document.createElement('button');
  b.type='button';b.className='ytp-button slg-asl-btn';b.setAttribute('data-slg-button','');
  b.innerHTML=ICON;     // fixed markup above, no page or service text
  const track=document.createElement('span');track.className='slg-track';
  const bar2=document.createElement('span');bar2.className='slg-bar';
  const dot=document.createElement('span');dot.className='slg-dot';
  b.append(track,bar2,dot);
  b.addEventListener('click',e=>{e.preventDefault();e.stopPropagation();this.toggled();});
  // Keep YouTube's player shortcuts (space, k, f, ...) from firing while the button has focus and is pressed.
  b.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' ')e.stopPropagation();});
  const cc=bar.querySelector('.ytp-subtitles-button');
  if(cc&&cc.parentElement)cc.parentElement.insertBefore(b,cc);else bar.prepend(b);
  this.el=b;
  this.render();
  return true;
 }
 remove(){this.el?.remove();this.el=null;}

 /** `progress` (0..1) fills the line under the icon while the video's signing is being prepared; null: done. */
 set(on:boolean,tone:Tone=this.tone,detail=this.detail,progress:number|null=this.progress){
  this.on=on;this.tone=on?tone:'off';this.detail=detail;this.progress=on?progress:null;this.render();
 }

 private render(){
  const b=this.el;if(!b)return;
  b.setAttribute('aria-pressed',String(this.on));
  b.dataset['tone']=this.tone;
  if(this.progress===null){delete b.dataset['progress'];b.style.removeProperty('--slg-progress');}
  else{b.dataset['progress']='';b.style.setProperty('--slg-progress',String(Math.max(0.03,Math.min(1,this.progress))));}
  const what=this.on?'ASL signing is on':'ASL signing (off)';
  const tip=`${what}${this.on&&this.detail?': '+this.detail:''}. ${SIGNING_LABEL}.`;
  b.setAttribute('aria-label',this.on?'Turn off ASL signing':'Turn on ASL signing');
  b.title=tip;
  // YouTube's own tooltip reads this attribute on its buttons.
  b.setAttribute('data-title-no-tooltip',this.on?'ASL signing':'ASL signing (off)');
 }
}
