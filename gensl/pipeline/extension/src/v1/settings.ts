/** Stored settings for the audio-driven overlay. No viewing history, audio or text is stored. */
import { isFingerprint } from '../core/consent';
import type { Rect } from '../core/types';

export interface StoredConsent {fingerprint:string; decision:'accepted'|'declined'}
export interface V1Settings {
 enabled:boolean;
 geometry?:Rect;
 consent?:StoredConsent;
 showWhy:boolean;
 keepRehearsal:boolean;
}
export const KEY='slgV1';
export const DEFAULTS:V1Settings={enabled:false,showWhy:false,keepRehearsal:false};

export function sanitize(raw:unknown):V1Settings{
 const r=(raw&&typeof raw==='object'?raw:{}) as Record<string,unknown>;
 const out:V1Settings={enabled:r['enabled']===true,showWhy:r['showWhy']===true,keepRehearsal:r['keepRehearsal']===true};
 const g=r['geometry'] as Rect|undefined;
 if(g&&[g.x,g.y,g.width,g.height].every(Number.isFinite)&&g.width>0&&g.height>0)out.geometry={x:g.x,y:g.y,width:g.width,height:g.height};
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
 await chrome.storage.local.set({[KEY]:next});
 return next;
}
