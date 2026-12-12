/**
 * Property test for Overlay geometry (task 7.2, Property 15).
 *
 * One `fc.assert` runs `constrainRect` over generated scenarios. Each scenario picks:
 * - an aspect ratio in [0.5, 2.5], including both ends and values where `160 / aspect × aspect`
 *   rounds below 160;
 * - a viewport that fits the minimum rectangle at that aspect, from exactly the minimum (also
 *   fractional) up to about 3300 px per side;
 * - avoid rectangles: none, loose rectangles anywhere around the viewport (some with no area), a
 *   player layout built with `avoidRects` (controls bar found or not, caption window or band),
 *   bands or a hole that leave about the minimum size free, or one rectangle covering the whole
 *   viewport;
 * - a desired rectangle of one of three kinds: arbitrary values (including NaN, infinities, and
 *   negative sizes, as storage may hold), an aspect-locked size at any position, or a rectangle
 *   that already meets every constraint (the avoid rectangles it would cover are dropped).
 *
 * The minimum rectangle and the 8 px grid oracle are computed here, independent of `geometry.ts`.
 * The minimum follows the design's sizing formula: `h = max(120, 160 / aspect)`, raised by single
 * ulps until `h × aspect >= 160`, and `w = h × aspect`.
 *
 * Excluded: viewports smaller than the minimum rectangle at the generated aspect (for example a
 * viewport less than 320 px high at aspect 0.5). Property 15 covers only viewports at least the
 * minimum size. In that case the minimum size wins and the rectangle extends past the viewport by
 * design (see the "Known limit" note in `geometry.ts`), so it is not checked here.
 *
 * **Validates: Requirements 2.3, 2.4, 2.5, 2.6, 2.7**
 */
import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import { avoidRects, constrainRect, type ConstraintEnv } from './geometry';
import type { Rect, Size } from './types';

/** Requirement 2.4. */
const MIN_W = 160;
const MIN_H = 120;
/** Spacing of the grid oracle (design, Property 15). */
const GRID = 8;
/** Accepted relative aspect-ratio error (design, Property 15). */
const ASPECT_REL_ERROR = 1e-6;

// =================================================================================================
// Floating-point helpers and oracles
// =================================================================================================

const f64 = new Float64Array(1);
const u64 = new BigUint64Array(f64.buffer);

/** The next double above a positive finite `v`. */
function nextUp(v: number): number {
  f64[0] = v;
  u64[0] = (u64[0] ?? 0n) + 1n;
  return f64[0] ?? Number.NaN;
}

/** The next double below a positive finite `v`. */
function nextDown(v: number): number {
  f64[0] = v;
  u64[0] = (u64[0] ?? 0n) - 1n;
  return f64[0] ?? Number.NaN;
}

/** The minimum Overlay rectangle at `aspect`, by the design's sizing formula. */
function minimumSize(aspect: number): Size {
  let height = Math.max(MIN_H, MIN_W / aspect);
  while (height * aspect < MIN_W) height = nextUp(height);
  return { width: height * aspect, height };
}

/** Positive-area overlap. A rectangle with non-positive width or height covers nothing. */
function overlaps(a: Rect, b: Rect): boolean {
  return (
    a.width > 0 &&
    a.height > 0 &&
    b.width > 0 &&
    b.height > 0 &&
    a.x < b.x + b.width &&
    b.x < a.x + a.width &&
    a.y < b.y + b.height &&
    b.y < a.y + a.height
  );
}

/** True when some position on the plain 8 px grid holds `size` inside the viewport, clear of `avoid`. */
function gridOracleFindsPlacement(size: Size, viewport: Size, avoid: readonly Rect[]): boolean {
  for (let y = 0; y + size.height <= viewport.height; y += GRID) {
    for (let x = 0; x + size.width <= viewport.width; x += GRID) {
      const placed = { x, y, width: size.width, height: size.height };
      if (!avoid.some((a) => overlaps(placed, a))) return true;
    }
  }
  return false;
}

/** The plain checks of Property 15 for size, aspect, and viewport, written without tolerances. */
function sizeAspectViewportViolations(r: Rect, env: ConstraintEnv): string[] {
  const out: string[] = [];
  if (!(r.width >= MIN_W)) out.push(`width ${r.width} < ${MIN_W}`);
  if (!(r.height >= MIN_H)) out.push(`height ${r.height} < ${MIN_H}`);
  const aspectError = Math.abs(r.width / r.height / env.aspect - 1);
  if (!(aspectError <= ASPECT_REL_ERROR)) out.push(`aspect error ${aspectError} > ${ASPECT_REL_ERROR}`);
  if (!(r.x >= 0)) out.push(`x ${r.x} < 0`);
  if (!(r.y >= 0)) out.push(`y ${r.y} < 0`);
  if (!(r.x + r.width <= env.viewport.width)) out.push(`x + width ${r.x + r.width} > ${env.viewport.width}`);
  if (!(r.y + r.height <= env.viewport.height)) out.push(`y + height ${r.y + r.height} > ${env.viewport.height}`);
  return out;
}

// =================================================================================================
// Generators
// =================================================================================================

const EVEN_STEPS = 2 ** 30;

/**
 * A double spread evenly by value over `[min, max]`. `fc.double` alone spreads over the
 * representable doubles, so most of its values sit near zero.
 */
function evenDouble(min: number, max: number): fc.Arbitrary<number> {
  return fc.noBias(fc.integer({ min: 0, max: EVEN_STEPS })).map((n) => (n === EVEN_STEPS ? max : min + ((max - min) * n) / EVEN_STEPS));
}

/** A fraction in [0, 1]: often exactly 0 or 1, otherwise spread evenly. */
const fracArb: fc.Arbitrary<number> = fc.oneof(
  { weight: 1, arbitrary: fc.constantFrom(0, 1) },
  { weight: 4, arbitrary: evenDouble(0, 1) },
);

const aspectArb: fc.Arbitrary<number> = fc.oneof(
  { weight: 4, arbitrary: evenDouble(0.5, 2.5) },
  // Ends of the range, common media shapes, and values with rounding at the minimum width.
  { weight: 1, arbitrary: fc.constantFrom(0.5, 2.5, 9 / 16, 3 / 4, 1, 4 / 3, 16 / 9, 0.542, 0.505, 160.38 / 120) },
);

/** Extra viewport size beyond the minimum: none, a few fractional px, or up to 3000 px. */
const slackArb: fc.Arbitrary<number> = fc.oneof(
  { weight: 1, arbitrary: fc.constant(0) },
  { weight: 1, arbitrary: evenDouble(0, 16) },
  { weight: 4, arbitrary: fc.noBias(fc.integer({ min: 0, max: 3000 })) },
);

/** A viewport that fits `min`. Half are rounded up to whole px, as `innerWidth` and `innerHeight` are. */
function viewportArb(min: Size): fc.Arbitrary<Size> {
  return fc.record({ w: slackArb, h: slackArb, whole: fc.boolean() }).map(({ w, h, whole }) => {
    const width = min.width + w;
    const height = min.height + h;
    return whole ? { width: Math.ceil(width), height: Math.ceil(height) } : { width, height };
  });
}

/** Any rectangle around the viewport, sometimes with zero or negative width or height. */
function looseRectArb(vp: Size): fc.Arbitrary<Rect> {
  const side = (limit: number): fc.Arbitrary<number> =>
    fc.oneof(
      { weight: 6, arbitrary: evenDouble(1, 1.2 * limit) },
      { weight: 1, arbitrary: fc.constantFrom(0, -5) },
    );
  return fc.record({
    x: evenDouble(-0.25 * vp.width, 1.1 * vp.width),
    y: evenDouble(-0.25 * vp.height, 1.1 * vp.height),
    width: side(vp.width),
    height: side(vp.height),
  });
}

/** Controls bar and caption band of a player, as the content script builds them with `avoidRects`. */
function playerLayoutArb(vp: Size): fc.Arbitrary<Rect[]> {
  return fc
    .record({
      xFrac: evenDouble(-0.1, 0.5),
      yFrac: evenDouble(0, 0.4),
      wFrac: evenDouble(0.3, 1.1),
      hFrac: evenDouble(0.3, 1),
      controlsFound: fc.boolean(),
      controlsHeight: fc.integer({ min: 36, max: 72 }),
      caption: fc.option(
        fc.record({
          wFrac: evenDouble(0.2, 0.9),
          height: fc.integer({ min: 24, max: 120 }),
          lift: fc.integer({ min: 0, max: 80 }),
        }),
        { nil: null },
      ),
    })
    .map((s) => {
      const player = { x: s.xFrac * vp.width, y: s.yFrac * vp.height, width: s.wFrac * vp.width, height: s.hFrac * vp.height };
      const controls = s.controlsFound
        ? { x: player.x + 12, y: player.y + player.height - s.controlsHeight, width: player.width - 24, height: s.controlsHeight }
        : null;
      const captionBottom = controls ? controls.y : player.y + 0.8 * player.height;
      const caption = s.caption
        ? {
            x: player.x + ((1 - s.caption.wFrac) * player.width) / 2,
            y: captionBottom - s.caption.lift - s.caption.height,
            width: s.caption.wFrac * player.width,
            height: s.caption.height,
          }
        : null;
      return avoidRects(controls, caption, player);
    });
}

/**
 * Avoid rectangles that leave little or no free area: two bands leaving a strip about the minimum
 * height or width, four rectangles leaving a hole about the minimum size, or a full cover.
 */
function tightArb(vp: Size, min: Size): fc.Arbitrary<Rect[]> {
  const deltaArb = fc.oneof(fc.integer({ min: -4, max: 12 }), evenDouble(-4, 12));
  const strips = fc
    .record({ vertical: fc.boolean(), delta: deltaArb, at: fracArb })
    .map(({ vertical, delta, at }): Rect[] => {
      if (!vertical) {
        const gap = min.height + delta;
        const top = at * Math.max(0, vp.height - gap);
        return [
          { x: 0, y: 0, width: vp.width, height: top },
          { x: 0, y: top + gap, width: vp.width, height: vp.height - top - gap },
        ];
      }
      const gap = min.width + delta;
      const left = at * Math.max(0, vp.width - gap);
      return [
        { x: 0, y: 0, width: left, height: vp.height },
        { x: left + gap, y: 0, width: vp.width - left - gap, height: vp.height },
      ];
    });
  const hole = fc
    .record({ dw: deltaArb, dh: deltaArb, atX: fracArb, atY: fracArb })
    .map(({ dw, dh, atX, atY }): Rect[] => {
      const w = min.width + dw;
      const h = min.height + dh;
      const left = atX * Math.max(0, vp.width - w);
      const top = atY * Math.max(0, vp.height - h);
      return [
        { x: 0, y: 0, width: vp.width, height: top },
        { x: 0, y: top + h, width: vp.width, height: vp.height - top - h },
        { x: 0, y: top, width: left, height: h },
        { x: left + w, y: top, width: vp.width - left - w, height: h },
      ];
    });
  const fullCover = fc.constant<Rect[]>([{ x: -1, y: -1, width: vp.width + 2, height: vp.height + 2 }]);
  return fc.oneof(strips, hole, fullCover);
}

function avoidArb(vp: Size, min: Size): fc.Arbitrary<Rect[]> {
  return fc.oneof(
    fc.constant<Rect[]>([]),
    fc.array(looseRectArb(vp), { minLength: 1, maxLength: 5 }),
    playerLayoutArb(vp),
    fc.tuple(playerLayoutArb(vp), fc.array(looseRectArb(vp), { minLength: 1, maxLength: 2 })).map(([a, b]) => [...a, ...b]),
    tightArb(vp, min),
  );
}

type DesiredKind = 'arbitrary' | 'aspect-locked' | 'valid';

interface Desired {
  kind: DesiredKind;
  rect: Rect;
}

/** A position in `[0, limit − size]` with `v + size <= limit` in floating point. */
function placeOnAxis(frac: number, size: number, limit: number): number {
  let v = frac * (limit - size);
  while (v > 0 && v + size > limit) v = nextDown(v);
  return Math.max(0, v);
}

/** A rectangle that meets the size, aspect, and viewport constraints. Avoid rectangles are handled by the caller. */
function validRectArb(vp: Size, aspect: number, min: Size): fc.Arbitrary<Rect> {
  return fc
    .record({
      hFrac: fracArb,
      // Width off by less than the accepted aspect error.
      skew: fc.oneof(fc.constant(0), evenDouble(-5e-7, 5e-7)),
      xFrac: fracArb,
      yFrac: fracArb,
    })
    .map(({ hFrac, skew, xFrac, yFrac }) => {
      let maxH = Math.min(vp.height, vp.width / aspect);
      while (maxH * aspect > vp.width) maxH = nextDown(maxH);
      maxH = Math.max(min.height, maxH);
      const height = Math.min(maxH, Math.max(min.height, min.height + hFrac * (maxH - min.height)));
      const exactWidth = height * aspect;
      const skewed = exactWidth * (1 + skew);
      const width = skewed >= MIN_W && skewed <= vp.width ? skewed : exactWidth;
      return { x: placeOnAxis(xFrac, width, vp.width), y: placeOnAxis(yFrac, height, vp.height), width, height };
    });
}

function desiredArb(vp: Size, aspect: number, min: Size): fc.Arbitrary<Desired> {
  const coord = (limit: number): fc.Arbitrary<number> =>
    fc.oneof(
      { weight: 10, arbitrary: evenDouble(-limit, 2 * limit) },
      // Values near zero, and what storage might hold.
      { weight: 2, arbitrary: fc.double({ min: -limit, max: 2 * limit, noNaN: true }) },
      { weight: 1, arbitrary: fc.constantFrom(Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -0, 0) },
    );
  const length = fc.oneof(
    { weight: 10, arbitrary: evenDouble(-100, 5000) },
    { weight: 1, arbitrary: fc.constantFrom(0, MIN_H, MIN_W, Number.NaN, Number.POSITIVE_INFINITY) },
  );
  return fc.oneof(
    fc
      .record({ x: coord(vp.width), y: coord(vp.height), width: length, height: length })
      .map((rect) => ({ kind: 'arbitrary' as const, rect })),
    fc
      .record({ x: coord(vp.width), y: coord(vp.height), height: evenDouble(0, 1.5 * vp.height) })
      .map(({ x, y, height }) => ({ kind: 'aspect-locked' as const, rect: { x, y, width: height * aspect, height } })),
    validRectArb(vp, aspect, min).map((rect) => ({ kind: 'valid' as const, rect })),
  );
}

interface Scenario {
  env: ConstraintEnv;
  min: Size;
  desired: Desired;
}

const scenarioArb: fc.Arbitrary<Scenario> = aspectArb.chain((aspect) => {
  const min = minimumSize(aspect);
  return viewportArb(min).chain((viewport) =>
    fc.record({ avoid: avoidArb(viewport, min), desired: desiredArb(viewport, aspect, min) }).map(({ avoid, desired }) => {
      // A desired rectangle that already meets every constraint covers no avoid rectangle.
      const kept = desired.kind === 'valid' ? avoid.filter((a) => !overlaps(desired.rect, a)) : avoid;
      const env: ConstraintEnv = { viewport, avoid: kept, minW: MIN_W, minH: MIN_H, aspect };
      return { env, min, desired };
    }),
  );
});

// =================================================================================================
// Property 15
// =================================================================================================

describe('Property 15: Overlay geometry constraints hold', () => {
  // Feature: sign-lang-gen-youtube-overlay, Property 15: For any viewport at least the minimum size,
  // aspect ratio in [0.5, 2.5], set of avoid rectangles, and desired rectangle, constrainRect returns
  // a rectangle that is at least 160 by 120 CSS px; keeps the aspect ratio within 1e-6 relative
  // error; lies fully inside the viewport; intersects no avoid rectangle whenever an 8 px grid
  // oracle finds a non-intersecting placement at minimum size; and is a fixed point, so
  // constrainRect(r) == r. A desired rectangle that already satisfies all constraints is returned
  // unchanged.
  it('constrainRect meets the size, aspect, viewport, and avoid constraints and is a fixed point', () => {
    fc.assert(
      fc.property(scenarioArb, ({ env, min, desired }) => {
        if (desired.kind === 'valid') {
          // Guards the generator: this rectangle must already meet every constraint.
          expect(sizeAspectViewportViolations(desired.rect, env), 'generated valid rectangle').toEqual([]);
        }

        const result = constrainRect(desired.rect, env);
        const { rect } = result;

        expect(sizeAspectViewportViolations(rect, env)).toEqual([]);

        if (gridOracleFindsPlacement(min, env.viewport, env.avoid)) {
          expect(result.overlapUnavoidable).toBe(false);
        }
        if (!result.overlapUnavoidable) {
          expect(env.avoid.filter((a) => overlaps(rect, a))).toEqual([]);
        }

        expect(constrainRect(rect, env).rect).toStrictEqual(rect);

        if (desired.kind === 'valid') {
          expect(result).toStrictEqual({ rect: desired.rect, overlapUnavoidable: false });
        }
      }),
      // About 100 runs for each of the three kinds of desired rectangle.
      { numRuns: 300 },
    );
  });
});
