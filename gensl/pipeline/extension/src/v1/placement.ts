/**
 * Where the signing window sits. Pure functions, no DOM, so they are unit tested directly.
 *
 * The window's spot is remembered relative to the video player (fractions of its width and height),
 * not the browser window, so it stays in the same corner of the video when the player changes size:
 * theater mode, full screen, a narrower window.
 */
import type { Rect } from '../core/types';

/** Spot and size as fractions of the player: left edge, top edge, width. */
export interface Anchor {fx:number; fy:number; fw:number}

export type SizeName='small'|'medium'|'large';
/** Window width as a fraction of the player width, per size choice. */
export const SIZES:Record<SizeName,number>={small:0.2,medium:0.28,large:0.38};
export const DEFAULT_SIZE:SizeName='medium';
/** Gap between the window and the player's edge when it sits in a corner, CSS px. */
export const INSET=8;
/** A window dropped this close to a player edge snaps onto it, CSS px. */
export const SNAP=28;

export function isAnchor(a:unknown):a is Anchor{
 if(!a||typeof a!=='object')return false;
 const {fx,fy,fw}=a as Record<string,unknown>;
 return [fx,fy,fw].every(v=>typeof v==='number'&&Number.isFinite(v))&&(fw as number)>0&&(fw as number)<=1
  &&(fx as number)>-1&&(fx as number)<2&&(fy as number)>-1&&(fy as number)<2;
}

export function rectFromAnchor(a:Anchor,player:Rect,aspect:number):Rect{
 const width=a.fw*player.width;
 return {x:player.x+a.fx*player.width,y:player.y+a.fy*player.height,width,height:width/aspect};
}

export function anchorFromRect(r:Rect,player:Rect):Anchor{
 return {fx:(r.x-player.x)/player.width,fy:(r.y-player.y)/player.height,fw:Math.min(1,r.width/player.width)};
}

/** First spot: bottom-right of the video, just above the controls bar, like a TV interpreter. */
export function defaultAnchor(player:Rect,controls:Rect|null,aspect:number,size:SizeName=DEFAULT_SIZE):Anchor{
 const width=SIZES[size]*player.width,height=width/aspect;
 const bottom=controls&&controls.y>player.y?controls.y:player.y+player.height;
 const r={x:player.x+player.width-INSET-width,y:Math.max(player.y+INSET,bottom-INSET-height),width,height};
 return anchorFromRect(r,player);
}

/** Same size choice, keeping the window's centre where it is. */
export function resized(a:Anchor,player:Rect,aspect:number,size:SizeName):Anchor{
 const r=rectFromAnchor(a,player,aspect);
 const width=SIZES[size]*player.width,height=width/aspect;
 return anchorFromRect({x:r.x+r.width/2-width/2,y:r.y+r.height/2-height/2,width,height},player);
}

/** Snaps a dropped window onto a nearby player edge (or the controls bar for the bottom edge). */
export function snapToPlayer(r:Rect,player:Rect,controls:Rect|null,threshold=SNAP):Rect{
 const out={...r};
 const left=player.x+INSET,right=player.x+player.width-INSET-r.width;
 const top=player.y+INSET,bottom=(controls&&controls.y>player.y?controls.y:player.y+player.height)-INSET-r.height;
 if(Math.abs(r.x-left)<=threshold)out.x=left;else if(Math.abs(r.x-right)<=threshold)out.x=right;
 if(Math.abs(r.y-top)<=threshold)out.y=top;else if(Math.abs(r.y-bottom)<=threshold)out.y=bottom;
 return out;
}

export type Corner='nw'|'ne'|'sw'|'se';
/**
 * Resizing by dragging one corner: the opposite corner stays put, the shape keeps its aspect ratio,
 * and the width never drops below `minW`. The larger of the two drag distances wins.
 */
export function resizeFromCorner(start:Rect,corner:Corner,dx:number,dy:number,aspect:number,minW:number,maxW=Infinity):Rect{
 const sx=corner==='ne'||corner==='se'?1:-1,sy=corner==='sw'||corner==='se'?1:-1;
 const byX=sx*dx,byY=sy*dy*aspect;
 const grow=Math.abs(byX)>=Math.abs(byY)?byX:byY;
 const width=Math.min(maxW,Math.max(minW,start.width+grow)),height=width/aspect;
 const x=sx>0?start.x:start.x+start.width-width;
 const y=sy>0?start.y:start.y+start.height-height;
 return {x,y,width,height};
}

/** The clickable box around the character, as fractions of the window (sent by the avatar page). */
export interface Bounds {x:number; y:number; w:number; h:number}
/** Used until the avatar reports where the character is: the middle of the window. */
export const DEFAULT_BOUNDS:Bounds={x:0.22,y:0.12,w:0.56,h:0.88};

export function cleanBounds(b:unknown):Bounds|null{
 if(!b||typeof b!=='object')return null;
 const r=b as Record<string,unknown>;
 const v=[r['x'],r['y'],r['w'],r['h']];
 if(!v.every(n=>typeof n==='number'&&Number.isFinite(n)))return null;
 const [x,y,w,h]=(v as number[]).map(n=>Math.min(1,Math.max(0,n))) as [number,number,number,number];
 // Too small to click (character off screen, or a bad report): keep the old box.
 if(w<0.1||h<0.1)return null;
 return {x,y,w:Math.min(w,1-x),h:Math.min(h,1-y)};
}
