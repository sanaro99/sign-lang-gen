/**
 * The viewer's own angle on the signer: drag on him in the open window to turn the 3D view, scroll to zoom.
 * Relative to the avatar's upper-body framing; the avatar page applies it (gensl.view, gensl/DRIVING.md). Pure.
 */
export interface View {yawDeg:number; pitchDeg:number; zoom:number}

export const DEFAULT_VIEW:View={yawDeg:0,pitchDeg:0,zoom:1};
export const VIEW_LIMITS={yawDeg:[-70,70],pitchDeg:[-15,35],zoom:[0.5,1.8]} as const;
/** Degrees the view turns per pixel dragged. */
export const TURN_DEG_PER_PX=0.4;

const clamp=(v:unknown,[lo,hi]:readonly [number,number],d:number)=>typeof v==='number'&&Number.isFinite(v)?Math.min(hi,Math.max(lo,v)):d;

/** A stored or received view, with every value inside its limits; null when it is not a view at all. */
export function cleanView(raw:unknown):View|null{
 if(!raw||typeof raw!=='object')return null;
 const r=raw as Record<string,unknown>;
 return {yawDeg:clamp(r['yawDeg'],VIEW_LIMITS.yawDeg,0),pitchDeg:clamp(r['pitchDeg'],VIEW_LIMITS.pitchDeg,0),zoom:clamp(r['zoom'],VIEW_LIMITS.zoom,1)};
}
/** Dragging by (dx, dy) pixels turns him with the pointer: right shows more of his left side, down tips him toward you. */
export function turned(v:View,dx:number,dy:number):View{
 return cleanView({...v,yawDeg:v.yawDeg-dx*TURN_DEG_PER_PX,pitchDeg:v.pitchDeg+dy*TURN_DEG_PER_PX*0.75})!;
}
/** A wheel step: scrolling up (negative deltaY) comes closer. */
export function zoomed(v:View,deltaY:number):View{
 return cleanView({...v,zoom:v.zoom*Math.exp(-deltaY*0.0015)})!;
}
export const isDefaultView=(v:View)=>v.yawDeg===0&&v.pitchDeg===0&&v.zoom===1;
