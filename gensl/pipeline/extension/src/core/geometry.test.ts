/**
 * Example tests for `geometry.ts`.
 *
 * - Task 7.1, implementation details: the intersection rule, the floating-point nudges, the grid
 *   fallback, the shrink steps, and the avoid list with the controls bar present.
 * - Task 7.4, geometry examples (Requirements 2.5, 2.7, 2.8): default placement, the
 *   `overlapUnavoidable` case, the missing-controls fallback band, restore of an off-screen stored
 *   rectangle, a viewport smaller than the minimum rectangle, and `resizeBy` keeping the top-left
 *   corner.
 *
 * Property 15 and Property 17 (tasks 7.2 and 7.3) are in `geometry.property.test.ts` and
 * `geometry.keyboard.property.test.ts`.
 */
import { describe, expect, it } from 'vitest';
import {
  avoidRects,
  CAPTION_BAND_FRACTION,
  constrainRect,
  CONTROLS_FALLBACK_BAND_FRACTION,
  defaultPlacement,
  intersects,
  MIN_HEIGHT,
  MIN_WIDTH,
  resizeBy,
  type ConstraintEnv,
} from './geometry';
import type { Rect } from './types';

function makeEnv(overrides: Partial<ConstraintEnv> = {}): ConstraintEnv {
  return {
    viewport: { width: 1280, height: 720 },
    avoid: [],
    minW: MIN_WIDTH,
    minH: MIN_HEIGHT,
    aspect: 4 / 3,
    ...overrides,
  };
}

/** The checks a caller writes directly, without tolerances, plus the fixed point. */
function expectWithinConstraints(rect: Rect, env: ConstraintEnv): void {
  expect(rect.width).toBeGreaterThanOrEqual(env.minW);
  expect(rect.height).toBeGreaterThanOrEqual(env.minH);
  expect(rect.x).toBeGreaterThanOrEqual(0);
  expect(rect.y).toBeGreaterThanOrEqual(0);
  expect(rect.x + rect.width).toBeLessThanOrEqual(env.viewport.width);
  expect(rect.y + rect.height).toBeLessThanOrEqual(env.viewport.height);
  expect(Math.abs(rect.width / rect.height / env.aspect - 1)).toBeLessThanOrEqual(1e-6);
  for (const a of env.avoid) expect(intersects(rect, a)).toBe(false);
  expect(constrainRect(rect, env)).toEqual({ rect, overlapUnavoidable: false });
}

describe('intersects', () => {
  it('needs positive-area overlap', () => {
    const a = { x: 0, y: 0, width: 100, height: 100 };
    expect(intersects(a, { x: 99, y: 99, width: 10, height: 10 })).toBe(true);
    expect(intersects(a, { x: 100, y: 0, width: 10, height: 10 })).toBe(false);
    expect(intersects(a, { x: 0, y: 100, width: 10, height: 10 })).toBe(false);
    expect(intersects(a, { x: 50, y: 50, width: 0, height: 10 })).toBe(false);
  });
});

describe('constrainRect floating-point edges', () => {
  it('keeps the minimum width where minW / aspect × aspect rounds below minW', () => {
    // (160 / 0.542) * 0.542 === 159.99999999999997
    const env = makeEnv({ aspect: 0.542 });
    const { rect } = constrainRect({ x: 10, y: 10, width: 0, height: 0 }, env);
    expectWithinConstraints(rect, env);
  });

  it('fits the viewport width where vw / aspect × aspect rounds above vw', () => {
    // (1920 / 0.505) * 0.505 === 1920.0000000000002
    const env = makeEnv({ viewport: { width: 1920, height: 4000 }, aspect: 0.505 });
    const { rect } = constrainRect({ x: 0, y: 0, width: 1e6, height: 1e6 }, env);
    expectWithinConstraints(rect, env);
  });

  it('clamps to the right edge where (vw − w) + w rounds above vw', () => {
    // (1280.7 - 160.38) + 160.38 > 1280.7
    const env = makeEnv({ viewport: { width: 1280.7, height: 720 }, aspect: 160.38 / 120 });
    const { rect } = constrainRect({ x: 5000, y: 0, width: 160.38, height: 120 }, env);
    expect(rect.width).toBe(160.38);
    expectWithinConstraints(rect, env);
  });
});

describe('constrainRect search', () => {
  it('falls back to the 8 px grid when no avoid-edge candidate fits', () => {
    // A free 220 by 120 area at x ∈ [100, 320], y ∈ [40, 160]. Every candidate next to an avoid
    // edge, taken from the desired corner (0, 0), lands on another avoid rectangle.
    const env = makeEnv({
      viewport: { width: 320, height: 240 },
      avoid: [
        { x: 0, y: 0, width: 320, height: 40 },
        { x: 0, y: 160, width: 320, height: 80 },
        { x: 0, y: 40, width: 100, height: 120 },
      ],
    });
    const result = constrainRect({ x: 0, y: 0, width: 160, height: 120 }, env);
    expect(result).toEqual({ rect: { x: 104, y: 40, width: 160, height: 120 }, overlapUnavoidable: false });
    expectWithinConstraints(result.rect, env);
  });

  it('shrinks in 10 % steps until a placement clears the avoid rectangles', () => {
    const env = makeEnv({
      viewport: { width: 640, height: 480 },
      avoid: [{ x: 0, y: 200, width: 640, height: 280 }],
    });
    const result = constrainRect({ x: 100, y: 50, width: 400, height: 300 }, env);
    expect(result.overlapUnavoidable).toBe(false);
    // 300 × 0.9⁴ ≈ 196.8 is the first step that fits above y = 200.
    expect(result.rect.height).toBeGreaterThan(180);
    expect(result.rect.height).toBeLessThanOrEqual(200);
    expectWithinConstraints(result.rect, env);
  });

  it('rejects an invalid environment', () => {
    expect(() => constrainRect({ x: 0, y: 0, width: 160, height: 120 }, makeEnv({ aspect: 0 }))).toThrow(RangeError);
  });
});

describe('avoidRects with the controls bar found', () => {
  const player = { x: 0, y: 56, width: 1280, height: 720 };
  const controls = { x: 12, y: 728, width: 1256, height: 48 };

  it('uses the visible caption window as the caption band', () => {
    const caption = { x: 400, y: 640, width: 480, height: 60 };
    expect(avoidRects(controls, caption, player)).toEqual([controls, caption]);
  });

  it('reserves 15 % of the player height above the controls bar when no caption is visible', () => {
    const band = CAPTION_BAND_FRACTION * player.height;
    expect(avoidRects(controls, null, player)).toEqual([
      controls,
      { x: 0, y: 728 - band, width: 1280, height: band },
    ]);
  });
});

// =================================================================================================
// Task 7.4: geometry examples
// =================================================================================================

describe('avoidRects with the controls bar not found', () => {
  const player = { x: 0, y: 56, width: 1280, height: 720 };

  it('reserves a bottom band of 20 % of the player height', () => {
    const band = CONTROLS_FALLBACK_BAND_FRACTION * player.height; // 144
    expect(avoidRects(null, null, player)).toEqual([{ x: 0, y: 56 + 720 - band, width: 1280, height: band }]);
  });

  it('lists the visible caption window after the bottom band', () => {
    const band = CONTROLS_FALLBACK_BAND_FRACTION * player.height;
    const caption = { x: 400, y: 560, width: 480, height: 60 };
    expect(avoidRects(null, caption, player)).toEqual([
      { x: 0, y: 56 + 720 - band, width: 1280, height: band },
      caption,
    ]);
  });
});

describe('avoidRects with the player rectangle null', () => {
  const controls = { x: 12, y: 728, width: 1256, height: 48 };
  const caption = { x: 400, y: 640, width: 480, height: 60 };

  it('leaves out the bands that depend on the player', () => {
    expect(avoidRects(controls, null, null)).toEqual([controls]);
    expect(avoidRects(null, null, null)).toEqual([]);
  });

  it('keeps the controls bar and the caption window', () => {
    expect(avoidRects(controls, caption, null)).toEqual([controls, caption]);
    expect(avoidRects(null, caption, null)).toEqual([caption]);
  });
});

describe('defaultPlacement', () => {
  it('places the Overlay at the top-right corner of the player, inset 16 px, at 40 % of the player width', () => {
    // A 1280 by 720 player below a 56 px masthead. The Overlay is 512 by 384.
    const player = { x: 0, y: 56, width: 1280, height: 720 };
    const controls = { x: 12, y: 728, width: 1256, height: 48 };
    const env = makeEnv({ viewport: { width: 1280, height: 800 }, avoid: avoidRects(controls, null, player) });
    expect(defaultPlacement(player, env)).toEqual({
      rect: { x: 1280 - 16 - 512, y: 56 + 16, width: 512, height: 384 },
      overlapUnavoidable: false,
    });
  });

  it('applies the minimum size on a small player', () => {
    // 40 % of a 400 px player reaches the 160 px minimum width.
    const player = { x: 40, y: 56, width: 400, height: 225 };
    const controls = { x: 52, y: 233, width: 376, height: 48 };
    const env = makeEnv({ avoid: avoidRects(controls, null, player) });
    expect(defaultPlacement(player, env)).toEqual({
      rect: { x: 40 + 400 - 16 - 160, y: 56 + 16, width: 160, height: 120 },
      overlapUnavoidable: false,
    });
  });

  it('moves the first placement off the Player_Controls and the caption band', () => {
    // On a 300 px tall player, the default 512 by 384 rectangle at y = 16 would reach y = 400 and
    // cover the caption band (y 207 to 252) and the controls bar (y 252 to 300). The only clear
    // spot at that size is below the controls bar.
    const player = { x: 0, y: 0, width: 1280, height: 300 };
    const controls = { x: 12, y: 252, width: 1256, height: 48 };
    const env = makeEnv({ avoid: avoidRects(controls, null, player) });
    const result = defaultPlacement(player, env);
    expect(result).toEqual({ rect: { x: 752, y: 300, width: 512, height: 384 }, overlapUnavoidable: false });
    expectWithinConstraints(result.rect, env);
  });

  it('keeps clear of the bottom band when the controls bar is not found', () => {
    // The 20 % band spans y 240 to 300. A readable 384 px tall rectangle
    // fits below the band in this viewport.
    const player = { x: 0, y: 0, width: 1280, height: 300 };
    const env = makeEnv({ avoid: avoidRects(null, null, player) });
    const result = defaultPlacement(player, env);
    expect(result).toEqual({ rect: { x: 752, y: 300, width: 512, height: 384 }, overlapUnavoidable: false });
    expectWithinConstraints(result.rect, env);
  });
});

describe('constrainRect when overlap is unavoidable', () => {
  it('returns the viewport-clamped rectangle with overlapUnavoidable = true', () => {
    // The controls bar (y 152 to 200) and a tall caption window (y 60 to 152) span the whole width
    // of a 320 by 200 viewport. The 60 px left above them is below the 120 px minimum height.
    const player = { x: 0, y: 0, width: 320, height: 200 };
    const controls = { x: 0, y: 152, width: 320, height: 48 };
    const caption = { x: 0, y: 60, width: 320, height: 92 };
    const env = makeEnv({ viewport: { width: 320, height: 200 }, avoid: avoidRects(controls, caption, player) });
    const result = constrainRect({ x: 200, y: 150, width: 200, height: 150 }, env);
    expect(result).toEqual({ rect: { x: 120, y: 50, width: 200, height: 150 }, overlapUnavoidable: true });
  });
});

describe('constrainRect restoring a stored rectangle', () => {
  it('moves a rectangle stored in a larger window back inside the current window and off the controls', () => {
    // Stored in a 1920 by 1080 window. Clamping alone gives y 420 to 720, which covers the caption
    // band (y 564 to 672) and the controls bar (y 672 to 720), so it moves above the band.
    const player = { x: 0, y: 0, width: 1280, height: 720 };
    const controls = { x: 12, y: 672, width: 1256, height: 48 };
    const env = makeEnv({ avoid: avoidRects(controls, null, player) });
    const result = constrainRect({ x: 1700, y: 900, width: 400, height: 300 }, env);
    expect(result).toEqual({ rect: { x: 880, y: 264, width: 400, height: 300 }, overlapUnavoidable: false });
    expectWithinConstraints(result.rect, env);
  });

  it('moves a rectangle stored at negative coordinates to the window origin', () => {
    const env = makeEnv();
    expect(constrainRect({ x: -500, y: -300, width: 320, height: 240 }, env)).toEqual({
      rect: { x: 0, y: 0, width: 320, height: 240 },
      overlapUnavoidable: false,
    });
  });

  it('shrinks a rectangle larger than the current window to fit, aspect locked', () => {
    const env = makeEnv();
    const result = constrainRect({ x: 100, y: 100, width: 1600, height: 1200 }, env);
    expect(result).toEqual({ rect: { x: 100, y: 0, width: 960, height: 720 }, overlapUnavoidable: false });
    expectWithinConstraints(result.rect, env);
  });
});

describe('constrainRect with a viewport smaller than the minimum rectangle', () => {
  it('keeps the minimum size and starts at 0 on both axes when both overflow', () => {
    const env = makeEnv({ viewport: { width: 150, height: 100 } });
    expect(constrainRect({ x: 50, y: 40, width: 200, height: 150 }, env)).toEqual({
      rect: { x: 0, y: 0, width: 160, height: 120 },
      overlapUnavoidable: false,
    });
  });

  it('starts at 0 only on the overflowing axis', () => {
    // Too narrow: x is 0, y is kept.
    const narrow = makeEnv({ viewport: { width: 150, height: 720 } });
    expect(constrainRect({ x: 50, y: 300, width: 200, height: 150 }, narrow).rect).toEqual({
      x: 0,
      y: 300,
      width: 160,
      height: 120,
    });
    // At aspect 1 the minimum is 160 by 160, taller than this 150 px viewport even though the
    // viewport is taller than MIN_HEIGHT. y is 0, x is kept.
    const short = makeEnv({ viewport: { width: 1280, height: 150 }, aspect: 1 });
    expect(constrainRect({ x: 500, y: 40, width: 200, height: 200 }, short).rect).toEqual({
      x: 500,
      y: 0,
      width: 160,
      height: 160,
    });
  });
});

describe('resizeBy', () => {
  const env = makeEnv();
  const rect = { x: 100, y: 80, width: 320, height: 240 };

  it('keeps the top-left corner and the aspect ratio', () => {
    expect(resizeBy(rect, 'width', 40, env)).toEqual({
      rect: { x: 100, y: 80, width: 360, height: 270 },
      overlapUnavoidable: false,
    });
    expect(resizeBy(rect, 'height', -30, env)).toEqual({
      rect: { x: 100, y: 80, width: 280, height: 210 },
      overlapUnavoidable: false,
    });
  });

  it('stops at the minimum size and keeps the top-left corner', () => {
    expect(resizeBy({ x: 100, y: 80, width: 160, height: 120 }, 'width', -10, env)).toEqual({
      rect: { x: 100, y: 80, width: 160, height: 120 },
      overlapUnavoidable: false,
    });
  });

  it('moves the corner only as far as needed to stay inside the viewport', () => {
    // 1000 + 340 would pass the 1280 px right edge.
    expect(resizeBy({ x: 1000, y: 80, width: 240, height: 180 }, 'width', 100, env)).toEqual({
      rect: { x: 940, y: 80, width: 340, height: 255 },
      overlapUnavoidable: false,
    });
  });
});
