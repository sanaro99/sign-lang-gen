/**
 * Property test for keyboard move and resize steps (task 7.3, Property 17).
 *
 * The key map (`src/core/keymap.ts`, task 17.3) does not exist yet, so this test drives the
 * geometry step functions `moveBy` and `resizeBy` with the design's 10 CSS px step:
 *
 * - Shift+Arrow moves the Overlay 10 px in the arrow's direction, in viewport coordinates where y
 *   grows downward: ArrowLeft x − 10, ArrowRight x + 10, ArrowUp y − 10, ArrowDown y + 10.
 * - Ctrl+Shift+Arrow resizes it by 10 px with the aspect ratio locked and the top-left corner kept:
 *   ArrowLeft and ArrowRight change the width, ArrowUp and ArrowDown the height. The design does
 *   not say which key of a pair grows and which shrinks, so both signs are checked on both axes.
 *
 * The expected rectangle before constraining (the oracle) is built in this file from the design's
 * rule, not taken from `geometry.ts`. Each step must equal `constrainRect` of its oracle. When the
 * oracle already meets every constraint (minimum size, aspect ratio, inside the viewport, clear of
 * every avoid rectangle), the step must return the oracle unchanged, so the Overlay moves or
 * resizes by exactly 10 px. Each run must contain both kinds of case, constrained and not.
 *
 * Environments: aspect ratio in [0.5, 2.5] and a viewport that fits the minimum rectangle at that
 * aspect ratio with at least 1 px to spare on each axis, as for Property 15, plus up to three
 * avoid rectangles. Pixel values are spread evenly over their ranges. The start geometry is `constrainRect` of a generated rectangle, so it is a
 * geometry the Overlay can hold.
 *
 * **Validates: Requirements 6.2, 6.3**
 */
import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import {
  constrainRect,
  intersects,
  MIN_HEIGHT,
  MIN_WIDTH,
  moveBy,
  resizeBy,
  type ConstraintEnv,
  type ResizeAxis,
} from './geometry';
import type { Rect, Size } from './types';

/** Keyboard step from the design's key table, CSS px. */
const KEYBOARD_STEP_PX = 10;

type ArrowKey = 'ArrowLeft' | 'ArrowRight' | 'ArrowUp' | 'ArrowDown';

const ARROW_KEYS: readonly ArrowKey[] = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'];

/** Unit direction of a Shift+Arrow move. */
const MOVE_DIRECTION: Record<ArrowKey, { dx: number; dy: number }> = {
  ArrowLeft: { dx: -1, dy: 0 },
  ArrowRight: { dx: 1, dy: 0 },
  ArrowUp: { dx: 0, dy: -1 },
  ArrowDown: { dx: 0, dy: 1 },
};

/** Side changed by a Ctrl+Shift+Arrow resize. */
const RESIZE_AXIS: Record<ArrowKey, ResizeAxis> = {
  ArrowLeft: 'width',
  ArrowRight: 'width',
  ArrowUp: 'height',
  ArrowDown: 'height',
};

interface Case {
  env: ConstraintEnv;
  start: Rect;
}

// =================================================================================================
// Generators
// =================================================================================================

const UNIFORM_STEPS = 2 ** 31 - 1;

/**
 * A CSS px value spread evenly over `[min, max]`: whole pixels, 1/64 px layout units, and
 * arbitrary fractions. `fc.double` alone picks evenly among representable doubles, which puts
 * nearly every value next to 0.
 */
function px(min: number, max: number): fc.Arbitrary<number> {
  return fc.oneof(
    fc.integer({ min: Math.ceil(min), max: Math.floor(max) }),
    fc.integer({ min: Math.ceil(min * 64), max: Math.floor(max * 64) }).map((v) => v / 64),
    fc.integer({ min: 0, max: UNIFORM_STEPS }).map((i) => min + ((max - min) * i) / UNIFORM_STEPS),
  );
}

/** Common media aspect ratios plus values spread over [0.5, 2.5]. */
const aspectArb = fc.oneof(fc.constantFrom(0.5, 9 / 16, 1, 4 / 3, 16 / 9, 2.5), px(0.5, 2.5));

/** Avoid rectangles shaped anywhere from thin bars to large blocks, some partly off-screen or empty. */
function avoidRectArb(viewport: Size): fc.Arbitrary<Rect> {
  return fc.record({
    x: px(-50, viewport.width),
    y: px(-50, viewport.height),
    width: px(0, viewport.width),
    height: px(0, viewport.height / 2),
  });
}

/** A viewport that fits the minimum rectangle at the aspect ratio with at least 1 px to spare. */
const envArb: fc.Arbitrary<ConstraintEnv> = aspectArb.chain((aspect) => {
  const minRectHeight = Math.max(MIN_HEIGHT, MIN_WIDTH / aspect);
  const minRectWidth = minRectHeight * aspect;
  return fc
    .record({ extraWidth: px(0, 2400), extraHeight: px(0, 1600) })
    .map(({ extraWidth, extraHeight }) => ({
      width: Math.ceil(minRectWidth) + 1 + extraWidth,
      height: Math.ceil(minRectHeight) + 1 + extraHeight,
    }))
    .chain((viewport) =>
      fc.array(avoidRectArb(viewport), { maxLength: 3 }).map((avoid) => ({
        viewport,
        avoid,
        minW: MIN_WIDTH,
        minH: MIN_HEIGHT,
        aspect,
      })),
    );
});

/** A coordinate inside or near the viewport, or far outside it so the start sits on an edge. */
function coordinateArb(limit: number): fc.Arbitrary<number> {
  return fc.oneof(px(-100, limit + 100), fc.constantFrom(-1e4, 0, limit, 1e4));
}

/** An environment and a start geometry produced by `constrainRect`. */
const caseArb: fc.Arbitrary<Case> = envArb.chain((env) =>
  fc
    .record({
      x: coordinateArb(env.viewport.width),
      y: coordinateArb(env.viewport.height),
      width: px(0, env.viewport.width * 1.5),
      height: px(0, env.viewport.height * 1.5),
    })
    .map((desired) => ({ env, start: constrainRect(desired, env).rect })),
);

const arrowKeyArb = fc.constantFrom(...ARROW_KEYS);
const resizeSignArb = fc.constantFrom(-1, 1);

// =================================================================================================
// Oracle checks
// =================================================================================================

/** The constraints of `constrainRect`, written out directly. */
function meetsAllConstraints(r: Rect, env: ConstraintEnv): boolean {
  return (
    r.width >= env.minW &&
    r.height >= env.minH &&
    r.x >= 0 &&
    r.y >= 0 &&
    r.x + r.width <= env.viewport.width &&
    r.y + r.height <= env.viewport.height &&
    Math.abs(r.width / r.height / env.aspect - 1) <= 1e-6 &&
    env.avoid.every((a) => !intersects(r, a))
  );
}

/** The rectangle `rect` shifted 10 px in the direction of `key`. */
function shiftedRect(rect: Rect, key: ArrowKey): Rect {
  const { dx, dy } = MOVE_DIRECTION[key];
  return {
    x: rect.x + dx * KEYBOARD_STEP_PX,
    y: rect.y + dy * KEYBOARD_STEP_PX,
    width: rect.width,
    height: rect.height,
  };
}

/** The rectangle `rect` with one side changed by `delta`, aspect locked, top-left corner kept. */
function resizedRect(rect: Rect, axis: ResizeAxis, delta: number, aspect: number): Rect {
  if (axis === 'width') {
    const width = rect.width + delta;
    return { x: rect.x, y: rect.y, width, height: width / aspect };
  }
  const height = rect.height + delta;
  return { x: rect.x, y: rect.y, width: height * aspect, height };
}

// =================================================================================================
// Property 17
// =================================================================================================

describe('Property 17: Keyboard move and resize use 10 px steps', () => {
  it('Shift+Arrow yields constrainRect of the rectangle shifted 10 px in the arrow direction', () => {
    let unconstrained = 0;
    let constrained = 0;
    fc.assert(
      fc.property(caseArb, arrowKeyArb, ({ env, start }, key) => {
        const { dx, dy } = MOVE_DIRECTION[key];
        const oracle = shiftedRect(start, key);
        const result = moveBy(start, dx * KEYBOARD_STEP_PX, dy * KEYBOARD_STEP_PX, env);
        expect(result).toEqual(constrainRect(oracle, env));

        if (meetsAllConstraints(oracle, env)) {
          unconstrained += 1;
          expect(result).toEqual({ rect: oracle, overlapUnavoidable: false });
          expect(result.rect.x - start.x).toBeCloseTo(dx * KEYBOARD_STEP_PX, 6);
          expect(result.rect.y - start.y).toBeCloseTo(dy * KEYBOARD_STEP_PX, 6);
        } else {
          constrained += 1;
        }
      }),
    );
    expect(unconstrained).toBeGreaterThan(0);
    expect(constrained).toBeGreaterThan(0);
  });

  it('Ctrl+Shift+Arrow yields constrainRect of the rectangle with its width (Left/Right) or height (Up/Down) changed by 10 px, aspect locked', () => {
    let unconstrained = 0;
    let constrained = 0;
    fc.assert(
      fc.property(caseArb, arrowKeyArb, resizeSignArb, ({ env, start }, key, sign) => {
        const axis = RESIZE_AXIS[key];
        const delta = sign * KEYBOARD_STEP_PX;
        const oracle = resizedRect(start, axis, delta, env.aspect);
        const result = resizeBy(start, axis, delta, env);
        expect(result).toEqual(constrainRect(oracle, env));

        if (meetsAllConstraints(oracle, env)) {
          unconstrained += 1;
          expect(result).toEqual({ rect: oracle, overlapUnavoidable: false });
          const changed = axis === 'width' ? result.rect.width - start.width : result.rect.height - start.height;
          expect(changed).toBeCloseTo(delta, 6);
          expect(result.rect.x).toBe(start.x);
          expect(result.rect.y).toBe(start.y);
        } else {
          constrained += 1;
        }
      }),
    );
    expect(unconstrained).toBeGreaterThan(0);
    expect(constrained).toBeGreaterThan(0);
  });
});
