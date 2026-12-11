/**
 * A service SigningPlan to one item for the Bruce avatar (D:\gitgit\sign-lang-gen-avatar\DRIVING.md).
 *
 * What the avatar can show from the plan today:
 * - the signs it knows (8 hand-made signs; others are skipped and listed),
 * - one grammar face per item (question, negation, conditional), from the Grammar_Track,
 * - an emotion face only when no grammar face applies (Requirement 6.8),
 * - an ASL mouth shape (CHA, OO) from emphasised size words,
 * - the planned duration, which carries the speaker's tempo and the time-budget fit.
 * This older item is used only when a plan has no motion handoff (slg-motion/1) or the avatar cannot play one;
 * the handoff carries per-sign size, tension, holds, signing space and a timed face track.
 */
import type { MotionHandoff, ServicePlan } from './protocol';

export interface AvatarNmm {yes_no_question:boolean; wh_question:boolean; conditional:boolean; negation:boolean}
export interface AvatarItem {
 gloss:string[];
 text:string;
 nmm:AvatarNmm;
 face?:'Happy'|'Sad'|'Surprised';
 mouth?:'CHA'|'OO';
 duration:number;
 rest:boolean;
}

/** Our ASLLRP-style tokens that name one of the avatar's signs. */
const ALIASES:Record<string,string>={
 'IX-1P':'ME','IX-1':'ME','ME':'ME','I':'ME',
 'IX-2P':'YOU','IX-2':'YOU','YOU':'YOU',
 'THANK-YOU':'THANK-YOU','THANKS':'THANK-YOU','THANK':'THANK-YOU',
 'I-LOVE-YOU':'I-LOVE-YOU','ILY':'I-LOVE-YOU',
 'HELLO':'HELLO','HI':'HELLO',
 'NOT':'NOT','DON\'T':'NOT','DOESN\'T':'NOT',
 'DEAF':'DEAF','UNDERSTAND':'UNDERSTAND',
};

export function avatarGloss(token:string):string{
 return ALIASES[token.toUpperCase()]??token.toUpperCase();
}

export function nmmFromPlan(plan:ServicePlan):AvatarNmm{
 const types=new Set((plan.plan?.grammar??[]).map(g=>g.type));
 return {yes_no_question:types.has('yn_question'),wh_question:types.has('wh_question'),
  conditional:types.has('conditional'),negation:types.has('negation')};
}

/** Emotion face, only when no grammar marker owns the face. */
export function affectFace(plan:ServicePlan,nmm:AvatarNmm):AvatarItem['face']{
 if(nmm.yes_no_question||nmm.wh_question||nmm.conditional||nmm.negation)return undefined;
 const d=plan.delivery;if(!d)return undefined;
 if(d.valence>=0.4)return 'Happy';
 if(d.valence<=-0.4&&d.arousal<=0.2)return 'Sad';
 if(d.arousal>=0.6&&Math.abs(d.valence)<0.2)return 'Surprised';
 return undefined;
}

export function toAvatarItem(plan:ServicePlan,opts:{moreQueued:boolean}={moreQueued:false}):AvatarItem|null{
 const signs=plan.plan?.signs;
 if(!signs||signs.length===0)return null;
 const nmm=nmmFromPlan(plan);
 const face=affectFace(plan,nmm);
 const mouth=signs.find(s=>s.mouth==='CHA'||s.mouth==='OO')?.mouth as AvatarItem['mouth']|undefined;
 const seconds=(plan.plan?.endMs??0)/1000;
 const item:AvatarItem={gloss:signs.map(s=>avatarGloss(s.gloss)),text:plan.english??'',nmm,
  duration:Math.min(15,Math.max(0.8,seconds||(plan.videoEndMs-plan.videoStartMs)/1000)),rest:!opts.moreQueued};
 if(face)item.face=face;
 if(mouth)item.mouth=mouth;
 return item;
}

/** Signs in a motion handoff with no recorded motion, hand-made sign or fingerspelling. */
export function motionGaps(m:MotionHandoff):string[]{
 return m.signs.filter(s=>s.kind==='missing').map(s=>s.raw||s.gloss);
}

/** Signs in a plan that the avatar does not know yet. */
export function unknownSigns(item:AvatarItem,known:readonly string[]):string[]{
 const k=new Set(known);
 return item.gloss.filter(g=>!k.has(g));
}
