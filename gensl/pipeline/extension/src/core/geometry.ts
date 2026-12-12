/**
 * Overlay geometry (design: "Overlay UI, geometry, and accessibility > Geometry"). Pure functions,
 * no DOM access. All values are CSS pixels in viewport coordinates.
 *
 * `constrainRect(desired, env)`:
 *
 * 1. Size. A desired size that already meets every size constraint (at least `minW` by `minH`,
 *    inside the viewport, width/height within `ASPECT_TOLERANCE` of `env.aspect`) is kept as is.
 *    Otherwise `h = max(desired.height, minH, minW / aspect)`, reduced to fit the viewport but
 *    never below the minimum, and `w = h × aspect`. `desired.width` is not used on this path.
 * 2. Clamp the position into the viewport: `x ∈ [0, vw − w]`, `y ∈ [0, vh − h]`, 0 when the range
 *    is empty. A coordinate already in range is kept.
 * 3. If the rectangle intersects an avoid rectangle, try, at the current size: candidates above,
 *    below, left, and right of each avoid rectangle (clamped into the viewport, kept only when they
 *    intersect no avoid rectangle, nearest first), then an 8 px grid scan. If neither fits, shrink
 *    the height by `SHRINK_FACTOR` per step, ending exactly at the minimum, and repeat. If still
 *    nothing fits, return the clamped rectangle of step 2 with `overlapUnavoidable = true`.
 *
 * "Nearest" compares the top-left corner of a placement with the top-left corner the clamped
 * rectangle would have at that size when kept on the same center. Ties keep the first candidate
 * in generation order (avoid rectangles in `env.avoid` order; above, below, left, right).
 *
 * The 8 px grid on each axis is `0, 8, 16, …` up to the largest in-viewport position, plus that
 * largest position itself. So the scan finds every placement that a plain 8 px grid finds.
 *
 * Floating-point care: positions and sizes are nudged by a few ulps where needed, so that the
 * checks a caller writes directly hold exactly: `x + width <= vw`, `y + height <= vh`,
 * `width >= minW`, `height >= minH`, and `intersects(result, a) === false` for placements found
 * in step 3. A result is a fixed point: `constrainRect(result.rect, env).rect` equals
 * `result.rect`, and a desired rectangle that already meets every constraint is returned
 * unchanged.
 *
 * Known limit: when the minimum size at `env.aspect` is larger than the viewport, the minimum
 * wins (Requirement 2.4), the rectangle is placed at 0 on the overflowing axis, and it extends
 * past the viewport. `overlapUnavoidable` reports avoid-rectangle overlap only.
 */
import type { Rect, Size } from './types';

/** Minimum Overlay width in CSS px (Requirement 2.4). */
export const MIN_WIDTH = 160;
/** Minimum Overlay height in CSS px (Requirement 2.4). */
export const MIN_HEIGHT = 120;
/** Spacing of the fallback grid scan, CSS px. */
export const GRID_STEP = 8;
/** Each shrink step multiplies the height by this factor, down to the minimum. */
export const SHRINK_FACTOR = 0.9;
/** Relative aspect-ratio error accepted when keeping a desired size unchanged. */
export const ASPECT_TOLERANCE = 1e-6;
/** Inset of the default placement from the player's top-right corner, CSS px. */
export const DEFAULT_INSET = 16;
/** Width of the default placement as a fraction of the player width. */
export const DEFAULT_WIDTH_FRACTION = 0.4;
/** Height of the caption band above the controls bar when no caption window is visible. */
export const CAPTION_BAND_FRACTION = 0.15;
/** Height of the bottom band reserved when the controls bar is not found. */
export const CONTROLS_FALLBACK_BAND_FRACTION = 0.2;

/** Input of `constrainRect`. Build `avoid` with `avoidRects`. */
export interface ConstraintEnv {
  /** Visible browser window, or the fullscreen element's viewport. */
  viewport: Size;
  /**
   * Rectangles the Overlay must not cover: Player_Controls and the caption band. Rectangles with a
   * non-positive width or height cover nothing and are ignored.
   */
  avoid: readonly Rect[];
  /** Normally `MIN_WIDTH`. */
  minW: number;
  /** Normally `MIN_HEIGHT`. */
  minH: number;
  /** Signing_Media width divided by height. */
  aspect: number;
}

export interface ConstrainResult {
  rect: Rect;
  /**
   * True when no placement down to the minimum size avoids every avoid rectangle. `rect` is then
   * the viewport-clamped rectangle and covers part of an avoid rectangle.
   */
  overlapUnavoidable: boolean;
}

/** `width` changes the width (Left/Right keys), `height` the height (Up/Down keys). */
export type ResizeAxis = 'width' | 'height';

interface Point {
  x: number;
  y: number;
}

interface HeightLimits {
  /** Smallest height whose aspect-locked width and the height meet the minimum. */
  min: number;
  /** Largest height whose aspect-locked rectangle fits the viewport. Below `min` if the minimum does not fit. */
  fit: number;
}

/**
 * True when `a` and `b` overlap with positive area. Rectangles that only share an edge do not
 * intersect, and a rectangle with non-positive width or height intersects nothing.
 */
export function intersects(a: Rect, b: Rect): boolean {
  return (
    hasArea(a) &&
    hasArea(b) &&
    a.x < b.x + b.width &&
    b.x < a.x + a.width &&
    a.y < b.y + b.height &&
    b.y < a.y + a.height
  );
}

/**
 * Constrains a requested Overlay rectangle: minimum size, aspect ratio, inside the viewport, and
 * clear of the avoid rectangles where possible. See the module comment for the algorithm.
 *
 * `desired` may come from storage, so NaN coordinates count as 0 and a NaN or infinite size falls
 * back to the sizing formula. Throws `RangeError` for an invalid `env` (non-finite or negative
 * viewport, non-positive `minW`, `minH`, or `aspect`, non-finite avoid rectangle values).
 */
export function constrainRect(desired: Rect, env: ConstraintEnv): ConstrainResult {
  assertValidEnv(env);
  const avoid = env.avoid.filter(hasArea);
  const limits = heightLimits(env);
  const size = initialSize(desired, env, limits);
  const clamped: Rect = {
    x: clampAxis(desired.x, size.width, env.viewport.width),
    y: clampAxis(desired.y, size.height, env.viewport.height),
    width: size.width,
    height: size.height,
  };
  if (!hitsAny(clamped, avoid)) return { rect: clamped, overlapUnavoidable: false };

  const centerX = clamped.x + size.width / 2;
  const centerY = clamped.y + size.height / 2;
  for (const s of sizesToTry(size, limits, env.aspect)) {
    const target: Point = { x: centerX - s.width / 2, y: centerY - s.height / 2 };
    const found = nearestCandidate(s, target, avoid, env.viewport) ?? nearestGridPosition(s, target, avoid, env.viewport);
    if (found) {
      return { rect: { x: found.x, y: found.y, width: s.width, height: s.height }, overlapUnavoidable: false };
    }
  }
  return { rect: clamped, overlapUnavoidable: true };
}

/**
 * Rectangles the Overlay must not cover, in this order:
 * - controls bar found: the controls bar, then the caption window when one is visible, otherwise
 *   a band of `CAPTION_BAND_FRACTION` of the player height directly above the controls bar,
 *   spanning the player width;
 * - controls bar not found: a bottom band of `CONTROLS_FALLBACK_BAND_FRACTION` of the player
 *   height spanning the player width, then the caption window when one is visible.
 *
 * Bands that depend on the player are left out while `playerRect` is null. Returns plain copies,
 * so DOMRect values can be passed in.
 */
export function avoidRects(controlsRect: Rect | null, captionRect: Rect | null, playerRect: Rect | null): Rect[] {
  const out: Rect[] = [];
  if (controlsRect) {
    out.push(copyRect(controlsRect));
    if (captionRect) {
      out.push(copyRect(captionRect));
    } else if (playerRect) {
      const bandHeight = CAPTION_BAND_FRACTION * playerRect.height;
      out.push({ x: playerRect.x, y: controlsRect.y - bandHeight, width: playerRect.width, height: bandHeight });
    }
    return out;
  }
  if (playerRect) {
    const bandHeight = CONTROLS_FALLBACK_BAND_FRACTION * playerRect.height;
    out.push({
      x: playerRect.x,
      y: playerRect.y + playerRect.height - bandHeight,
      width: playerRect.width,
      height: bandHeight,
    });
  }
  if (captionRect) out.push(copyRect(captionRect));
  return out;
}

/**
 * First placement: `DEFAULT_WIDTH_FRACTION` of the player width (sized by the same rules as
 * `constrainRect`, so the minimum applies), its top-right corner `DEFAULT_INSET` px inside the
 * player's top-right corner, then constrained.
 */
export function defaultPlacement(playerRect: Rect, env: ConstraintEnv): ConstrainResult {
  assertValidEnv(env);
  const width = DEFAULT_WIDTH_FRACTION * playerRect.width;
  const size = initialSize({ x: 0, y: 0, width, height: width / env.aspect }, env, heightLimits(env));
  return constrainRect(
    {
      x: playerRect.x + playerRect.width - DEFAULT_INSET - size.width,
      y: playerRect.y + DEFAULT_INSET,
      width: size.width,
      height: size.height,
    },
    env,
  );
}

/** `constrainRect` of `rect` shifted by `dx`, `dy` (size unchanged). */
export function moveBy(rect: Rect, dx: number, dy: number, env: ConstraintEnv): ConstrainResult {
  return constrainRect({ x: rect.x + dx, y: rect.y + dy, width: rect.width, height: rect.height }, env);
}

/**
 * `constrainRect` of `rect` with one side changed by `delta` and the other derived from
 * `env.aspect`, keeping the top-left corner:
 * - `width`: `{ x, y, width: rect.width + delta, height: (rect.width + delta) / env.aspect }`;
 * - `height`: `{ x, y, width: (rect.height + delta) × env.aspect, height: rect.height + delta }`.
 */
export function resizeBy(rect: Rect, axis: ResizeAxis, delta: number, env: ConstraintEnv): ConstrainResult {
  let width: number;
  let height: number;
  if (axis === 'width') {
    width = rect.width + delta;
    height = width / env.aspect;
  } else {
    height = rect.height + delta;
    width = height * env.aspect;
  }
  return constrainRect({ x: rect.x, y: rect.y, width, height }, env);
}

// =================================================================================================
// Internals
// =================================================================================================

function hasArea(r: Rect): boolean {
  return r.width > 0 && r.height > 0;
}

function hitsAny(r: Rect, avoid: readonly Rect[]): boolean {
  return avoid.some((a) => intersects(r, a));
}

function copyRect(r: Rect): Rect {
  return { x: r.x, y: r.y, width: r.width, height: r.height };
}

function isFinitePositive(v: number): boolean {
  return Number.isFinite(v) && v > 0;
}

function assertValidEnv(env: ConstraintEnv): void {
  const { viewport } = env;
  if (!(Number.isFinite(viewport.width) && viewport.width >= 0 && Number.isFinite(viewport.height) && viewport.height >= 0)) {
    throw new RangeError('geometry: viewport width and height must be finite and non-negative');
  }
  if (!(isFinitePositive(env.minW) && isFinitePositive(env.minH))) {
    throw new RangeError('geometry: minW and minH must be finite and positive');
  }
  if (!isFinitePositive(env.aspect)) {
    throw new RangeError('geometry: aspect must be finite and positive');
  }
  for (const a of env.avoid) {
    if (![a.x, a.y, a.width, a.height].every(Number.isFinite)) {
      throw new RangeError('geometry: avoid rectangles must have finite values');
    }
  }
}

/**
 * A value `v ≤ limit − size` with `v + size <= limit` in floating point. Starts at `limit − size`
 * and steps down by a few ulps only when rounding makes the sum overshoot.
 */
function fitBefore(limit: number, size: number): number {
  let v = limit - size;
  let step = Math.max(Math.abs(limit), Math.abs(size)) * Number.EPSILON || Number.MIN_VALUE;
  for (let i = 0; i < 64 && v + size > limit; i++) {
    v -= step;
    step *= 2;
  }
  return v;
}

/** The smallest practical `h` with `h × aspect >= target`. */
function heightAtLeast(target: number, aspect: number): number {
  let h = target / aspect;
  let step = h * Number.EPSILON || Number.MIN_VALUE;
  for (let i = 0; i < 64 && h * aspect < target; i++) {
    h += step;
    step *= 2;
  }
  return h;
}

/** The largest practical `h ≥ 0` with `h × aspect <= limit`. */
function heightAtMost(limit: number, aspect: number): number {
  let h = limit / aspect;
  let step = h * Number.EPSILON || Number.MIN_VALUE;
  for (let i = 0; i < 64 && h * aspect > limit; i++) {
    h -= step;
    step *= 2;
  }
  return Math.max(0, h);
}

function heightLimits(env: ConstraintEnv): HeightLimits {
  return {
    min: Math.max(env.minH, heightAtLeast(env.minW, env.aspect)),
    fit: Math.min(env.viewport.height, heightAtMost(env.viewport.width, env.aspect)),
  };
}

function meetsSizeConstraints(width: number, height: number, env: ConstraintEnv): boolean {
  return (
    width >= env.minW &&
    height >= env.minH &&
    width <= env.viewport.width &&
    height <= env.viewport.height &&
    Math.abs(width - height * env.aspect) <= ASPECT_TOLERANCE * height * env.aspect
  );
}

/** Step 1 of `constrainRect`. */
function initialSize(desired: Rect, env: ConstraintEnv, limits: HeightLimits): Size {
  if (meetsSizeConstraints(desired.width, desired.height, env)) {
    return { width: desired.width, height: desired.height };
  }
  const requested = Number.isNaN(desired.height) ? 0 : desired.height;
  const height = Math.max(limits.min, Math.min(requested, limits.fit));
  return { width: height * env.aspect, height };
}

/** Keeps `v` when `[v, v + size]` lies in `[0, limit]`, otherwise moves it to the nearest end. */
function clampAxis(v: number, size: number, limit: number): number {
  if (!(size <= limit)) return 0;
  if (Number.isNaN(v) || v < 0) return 0;
  if (v + size > limit) return Math.max(0, fitBefore(limit, size));
  return v;
}

/** The current size first, then shrink steps of `SHRINK_FACTOR`, ending exactly at the minimum. */
function sizesToTry(first: Size, limits: HeightLimits, aspect: number): Size[] {
  const sizes: Size[] = [first];
  let height = first.height;
  while (height > limits.min) {
    height = Math.max(limits.min, Math.min(limits.fit, height * SHRINK_FACTOR));
    sizes.push({ width: height * aspect, height });
  }
  return sizes;
}

function squaredDistance(a: Point, b: Point): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy;
}

/** Candidates above, below, left, and right of each avoid rectangle, nearest to `target`. */
function nearestCandidate(size: Size, target: Point, avoid: readonly Rect[], viewport: Size): Point | null {
  let best: Point | null = null;
  let bestDistance = Infinity;
  for (const a of avoid) {
    const raw: Point[] = [
      { x: target.x, y: fitBefore(a.y, size.height) },
      { x: target.x, y: a.y + a.height },
      { x: fitBefore(a.x, size.width), y: target.y },
      { x: a.x + a.width, y: target.y },
    ];
    for (const p of raw) {
      const candidate: Rect = {
        x: clampAxis(p.x, size.width, viewport.width),
        y: clampAxis(p.y, size.height, viewport.height),
        width: size.width,
        height: size.height,
      };
      if (hitsAny(candidate, avoid)) continue;
      const distance = squaredDistance(candidate, target);
      if (distance < bestDistance) {
        best = { x: candidate.x, y: candidate.y };
        bestDistance = distance;
      }
    }
  }
  return best;
}

/** Grid positions on one axis: `0, 8, 16, …` up to the largest in-viewport position, plus that position. */
interface GridAxis {
  count: number;
  at(i: number): number;
}

function gridAxis(size: number, limit: number): GridAxis {
  if (!(size <= limit)) return { count: 1, at: () => 0 };
  const last = Math.max(0, fitBefore(limit, size));
  let steps = Math.floor(last / GRID_STEP) + 1;
  // Include every multiple of the step that passes the plain check `v + size <= limit`, even when
  // `last` came out a few ulps lower.
  while (steps * GRID_STEP + size <= limit) steps += 1;
  const extra = (steps - 1) * GRID_STEP < last ? 1 : 0;
  return { count: steps + extra, at: (i) => (i < steps ? i * GRID_STEP : last) };
}

/** First index `i ≥ from` with `axis.at(i) >= value`, or `axis.count`. */
function firstIndexAtLeast(axis: GridAxis, value: number, from: number): number {
  let lo = from;
  let hi = axis.count;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (axis.at(mid) >= value) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

/** Last index `i ≤ upTo` with `axis.at(i) + size <= limit`, or −1. */
function lastIndexEndingBy(axis: GridAxis, size: number, limit: number, upTo: number): number {
  let lo = 0;
  let hi = upTo + 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (axis.at(mid) + size <= limit) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

/**
 * The free grid position in row `y` nearest to `targetX`. Scans right and left from `targetX`,
 * jumping past each avoid rectangle that blocks a position. Every skipped position intersects that
 * rectangle, so no free position is missed.
 */
function nearestFreeXInRow(xs: GridAxis, y: number, size: Size, targetX: number, avoid: readonly Rect[]): number | null {
  const blocker = (x: number): Rect | undefined =>
    avoid.find((a) => intersects({ x, y, width: size.width, height: size.height }, a));
  const start = firstIndexAtLeast(xs, targetX, 0);

  let right: number | null = null;
  for (let i = start; i < xs.count; ) {
    const x = xs.at(i);
    const hit = blocker(x);
    if (!hit) {
      right = x;
      break;
    }
    i = firstIndexAtLeast(xs, hit.x + hit.width, i + 1);
  }

  let left: number | null = null;
  for (let i = start - 1; i >= 0; ) {
    const x = xs.at(i);
    const hit = blocker(x);
    if (!hit) {
      left = x;
      break;
    }
    i = lastIndexEndingBy(xs, size.width, hit.x, i - 1);
  }

  if (left === null) return right;
  if (right === null) return left;
  return targetX - left <= right - targetX ? left : right;
}

/**
 * The free 8 px grid position nearest to `target`. Rows are visited in order of vertical distance
 * from `target`, and the scan stops once no remaining row can be nearer than the best found.
 */
function nearestGridPosition(size: Size, target: Point, avoid: readonly Rect[], viewport: Size): Point | null {
  const xs = gridAxis(size.width, viewport.width);
  const ys = gridAxis(size.height, viewport.height);
  let best: Point | null = null;
  let bestDistance = Infinity;
  let up = firstIndexAtLeast(ys, target.y, 0) - 1;
  let down = up + 1;
  while (up >= 0 || down < ys.count) {
    const upDistance = up >= 0 ? target.y - ys.at(up) : Infinity;
    const downDistance = down < ys.count ? ys.at(down) - target.y : Infinity;
    let y: number;
    if (upDistance <= downDistance) {
      y = ys.at(up);
      up -= 1;
    } else {
      y = ys.at(down);
      down += 1;
    }
    const dy = y - target.y;
    if (dy * dy >= bestDistance) break;
    const x = nearestFreeXInRow(xs, y, size, target.x, avoid);
    if (x === null) continue;
    const distance = squaredDistance({ x, y }, target);
    if (distance < bestDistance) {
      best = { x, y };
      bestDistance = distance;
    }
  }
  return best;
}
