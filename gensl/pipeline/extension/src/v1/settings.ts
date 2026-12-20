/** Stored settings for the audio-driven overlay. No viewing history, audio or text is stored. */
import { isFingerprint } from '../core/consent';
import type { Rect } from '../core/types';
import { isAnchor, type Anchor, type SizeName } from './placement';
import { cleanView, type View } from './view';

export interface StoredConsent {fingerprint:string; decision:'accepted'|'declined'}
/** What sits behind the avatar: nothing (only the signer shows), a soft shade, or a solid panel. */
export type Backdrop='clear'|'soft'|'solid';
export interface V1Settings {
 enabled:boolean;
 /** Old absolute spot in the browser window; used only when no player is found. */
 geometry?:Rect;
 /** Spot relative to the video player (placement.ts). */
 anchor?:Anchor;
 size:SizeName;
 backdrop:Backdrop;
 /** Show the gloss being signed under the avatar. */
 showGloss:boolean;
 /** The person's own angle and zoom on the signer (3D view). */
 view?:View;
 consent?:StoredConsent;
 showWhy:boolean;
 keepRehearsal:boolean;
}
export const KEY='slgV1';
export const DEFAULTS:V1Settings={enabled:false,showWhy:false,keepRehearsal:false,size:'medium',backdrop:'clear',showGloss:false};

export function sanitize(raw:unknown):V1Settings{
 const r=(raw&&typeof raw==='object'?raw:{}) as Record<string,unknown>;
 const out:V1Settings={enabled:r['enabled']===true,showWhy:r['showWhy']===true,keepRehearsal:r['keepRehearsal']===true,
  size:r['size']==='small'||r['size']==='large'?r['size']:'medium',
  backdrop:r['backdrop']==='soft'||r['backdrop']==='solid'?r['backdrop']:'clear',
  showGloss:r['showGloss']===true};
 const g=r['geometry'] as Rect|undefined;
 if(g&&[g.x,g.y,g.width,g.height].every(Number.isFinite)&&g.width>0&&g.height>0)out.geometry={x:g.x,y:g.y,width:g.width,height:g.height};
 const a=r['anchor'];
 if(isAnchor(a))out.anchor={fx:a.fx,fy:a.fy,fw:a.fw};
 const v=cleanView(r['view']);
 if(v)out.view=v;
 const c=r['consent'] as StoredConsent|undefined;
 if(c&&isFingerprint(c.fingerprint)&&(c.decision==='accepted'||c.decision==='declined'))out.consent={fingerprint:c.fingerprint,decision:c.decision};
 return out;
}
export async function load():Promise<V1Settings>{
 try{return sanitize((await chrome.storage.local.get(KEY))[KEY]);}catch{return {...DEFAULTS};}
}
export async function save(patch:Partial<V1Settings>):Promise<V1Settings>{
 const next=sanitize({...(await load()),...patch});
 if(patch.consent===undefined&&Object.hasOwn(patch,'consent'))delete next.consent;
 if(patch.anchor===undefined&&Object.hasOwn(patch,'anchor'))delete next.anchor;
 await chrome.storage.local.set({[KEY]:next});
 return next;
}
