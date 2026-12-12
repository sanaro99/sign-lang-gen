import { describe, expect, it } from 'vitest';
import fc from 'fast-check';
import { anchorFromRect, cleanBounds, defaultAnchor, INSET, isAnchor, rectFromAnchor, resized, resizeFromCorner, SIZES, snapToPlayer } from './placement';
import { DEFAULTS, sanitize } from './settings';

const player={x:100,y:60,width:1280,height:720};
const controls={x:100,y:60+720-48,width:1280,height:48};
const aspect=0.8;

describe('placement relative to the player', () => {
 it('starts bottom-right, just above the controls bar', () => {
  const r=rectFromAnchor(defaultAnchor(player,controls,aspect),player,aspect);
  expect(r.width).toBeCloseTo(SIZES.medium*player.width);
  expect(r.x+r.width).toBeCloseTo(player.x+player.width-INSET);
  expect(r.y+r.height).toBeCloseTo(controls.y-INSET);
 });
 it('keeps the same corner when the player changes size (theater mode, full screen)', () => {
  const a=defaultAnchor(player,controls,aspect);
  const big={x:0,y:0,width:1920,height:1080};
  const r=rectFromAnchor(a,big,aspect);
  expect(r.width/big.width).toBeCloseTo(a.fw);
  expect((r.x+r.width)/big.width).toBeGreaterThan(0.98);
 });
 it('round-trips rect -> anchor -> rect', () => {
  fc.assert(fc.property(fc.integer({min:0,max:1000}),fc.integer({min:0,max:600}),fc.integer({min:160,max:600}),(x,y,w)=>{
   const r={x:player.x+x,y:player.y+y,width:w,height:w/aspect};
   const back=rectFromAnchor(anchorFromRect(r,player),player,aspect);
   expect(back.x).toBeCloseTo(r.x);expect(back.y).toBeCloseTo(r.y);expect(back.width).toBeCloseTo(r.width);
  }));
 });
 it('changes size around the same centre', () => {
  const a=defaultAnchor(player,controls,aspect,'small');
  const r0=rectFromAnchor(a,player,aspect),r1=rectFromAnchor(resized(a,player,aspect,'large'),player,aspect);
  expect(r1.width).toBeCloseTo(SIZES.large*player.width);
  expect(r1.x+r1.width/2).toBeCloseTo(r0.x+r0.width/2);
  expect(r1.y+r1.height/2).toBeCloseTo(r0.y+r0.height/2);
 });
 it('snaps a window dropped near an edge onto it, and leaves one in the middle alone', () => {
  const near={x:player.x+20,y:controls.y-INSET-300-10,width:240,height:300};
  const s=snapToPlayer(near,player,controls);
  expect(s.x).toBe(player.x+INSET);expect(s.y+s.height).toBe(controls.y-INSET);
  const mid={x:500,y:300,width:240,height:300};
  expect(snapToPlayer(mid,player,controls)).toEqual(mid);
 });
 it('rejects stored anchors that are not numbers or out of range', () => {
  expect(isAnchor({fx:0.5,fy:0.5,fw:0.3})).toBe(true);
  expect(isAnchor({fx:'1',fy:0.5,fw:0.3})).toBe(false);
  expect(isAnchor({fx:0.5,fy:0.5,fw:0})).toBe(false);
  expect(isAnchor({fx:NaN,fy:0.5,fw:0.3})).toBe(false);
  expect(isAnchor(null)).toBe(false);
 });
});

describe('resizing from a corner', () => {
 const start={x:400,y:200,width:240,height:300};
 it('keeps the opposite corner fixed and the shape the same', () => {
  const nw=resizeFromCorner(start,'nw',-40,0,aspect,160);
  expect(nw.x+nw.width).toBeCloseTo(start.x+start.width);
  expect(nw.y+nw.height).toBeCloseTo(start.y+start.height);
  expect(nw.width/nw.height).toBeCloseTo(aspect);
  const se=resizeFromCorner(start,'se',0,50,aspect,160);
  expect(se.x).toBe(start.x);expect(se.y).toBe(start.y);expect(se.width).toBeCloseTo(start.width+50*aspect);
 });
 it('never goes below the minimum width or above the maximum', () => {
  fc.assert(fc.property(fc.constantFrom('nw','ne','sw','se' as const),fc.integer({min:-2000,max:2000}),fc.integer({min:-2000,max:2000}),(c,dx,dy)=>{
   const r=resizeFromCorner(start,c,dx,dy,aspect,160,900);
   expect(r.width).toBeGreaterThanOrEqual(160);expect(r.width).toBeLessThanOrEqual(900);
   expect(r.width/r.height).toBeCloseTo(aspect);
  }));
 });
});

describe('character bounds from the avatar page', () => {
 it('accepts a sensible box and clamps it into the frame', () => {
  expect(cleanBounds({x:0.2,y:0.1,w:0.6,h:0.9})).toEqual({x:0.2,y:0.1,w:0.6,h:0.9});
  expect(cleanBounds({x:-0.2,y:0.1,w:1.5,h:0.9})).toEqual({x:0,y:0.1,w:1,h:0.9});
 });
 it('ignores junk and boxes too small to click', () => {
  expect(cleanBounds({x:0.2,y:0.1,w:0.02,h:0.9})).toBeNull();
  expect(cleanBounds({x:'0',y:0,w:1,h:1})).toBeNull();
  expect(cleanBounds(null)).toBeNull();
 });
});

describe('settings', () => {
 it('defaults: signer only, medium size, no gloss line', () => {
  expect(sanitize({})).toEqual(DEFAULTS);
  expect(DEFAULTS).toMatchObject({backdrop:'clear',size:'medium',showGloss:false});
 });
 it('keeps valid new fields and drops bad ones', () => {
  expect(sanitize({size:'large',backdrop:'soft',showGloss:true,anchor:{fx:0.6,fy:0.4,fw:0.3}}))
   .toMatchObject({size:'large',backdrop:'soft',showGloss:true,anchor:{fx:0.6,fy:0.4,fw:0.3}});
  const bad=sanitize({size:'huge',backdrop:'neon',showGloss:'yes',anchor:{fx:0.6}});
  expect(bad).toMatchObject({size:'medium',backdrop:'clear',showGloss:false});
  expect(bad.anchor).toBeUndefined();
 });
});
