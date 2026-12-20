import { describe, expect, it } from 'vitest';
import { cleanView, DEFAULT_VIEW, isDefaultView, turned, VIEW_LIMITS, zoomed } from './view';
import { sanitize } from './settings';

describe('3D view of the signer', () => {
 it('turns with the pointer and stays inside its limits', () => {
  const v=turned(DEFAULT_VIEW,50,20);
  expect(v.yawDeg).toBeLessThan(0);                 // dragging right turns him to show his left side
  expect(v.pitchDeg).toBeGreaterThan(0);            // dragging down looks from a little above
  const far=turned(DEFAULT_VIEW,-5000,5000);
  expect(far.yawDeg).toBe(VIEW_LIMITS.yawDeg[1]);
  expect(far.pitchDeg).toBe(VIEW_LIMITS.pitchDeg[1]);
 });
 it('zooms in when scrolling up, within limits', () => {
  expect(zoomed(DEFAULT_VIEW,-100).zoom).toBeGreaterThan(1);
  expect(zoomed(DEFAULT_VIEW,100).zoom).toBeLessThan(1);
  expect(zoomed(DEFAULT_VIEW,1e6).zoom).toBe(VIEW_LIMITS.zoom[0]);
 });
 it('cleans stored or received views', () => {
  expect(cleanView(null)).toBeNull();
  expect(cleanView({yawDeg:'x',zoom:9})).toEqual({yawDeg:0,pitchDeg:0,zoom:VIEW_LIMITS.zoom[1]});
  expect(isDefaultView(cleanView({})!)).toBe(true);
 });
 it('is kept in the settings only when valid', () => {
  expect(sanitize({view:{yawDeg:30,pitchDeg:5,zoom:1.2}}).view).toEqual({yawDeg:30,pitchDeg:5,zoom:1.2});
  expect(sanitize({view:'front'}).view).toBeUndefined();
 });
});
