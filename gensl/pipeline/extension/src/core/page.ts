/**
 * Watch_Page classification and SPA_Navigation de-duplication (task 2.1).
 *
 * Pure functions only. The PageWatcher shell (`src/content/pageWatcher.ts`, task 16.3) routes every
 * navigation signal (Navigation API `navigatesuccess`, `yt-navigate-finish`, `popstate`, and a
 * 250 ms URL poll) to one idempotent `check()` built on `nextPageContext`. Because the event is
 * emitted only when the `PageContext` value changes, duplicate signals and same-video repeats produce
 * nothing, so a same-video SPA_Navigation never restarts the session (Requirement 3.9).
 *
 * Design: "Components and Interfaces > PageWatcher: Watch_Page detection and SPA_Navigation".
 */
import type { AppEventBody, PageContext } from './types';

/** The only host whose pages can be Watch_Pages. `m.youtube.com` and `music.youtube.com` are not. */
const WATCH_HOST = 'www.youtube.com';

/** The only Watch_Page path. Shorts (`/shorts/…`), embeds (`/embed/…`), and `/watch/` are other pages. */
const WATCH_PATH = '/watch';

/** A non-empty `v` value. No length check, so fixture IDs such as `FAKE_fixture_01` classify too. */
const VIDEO_ID = /^[A-Za-z0-9_-]+$/;

/** The `PageChanged` variant of `AppEventBody`, before the shell stamps it with `atMs`. */
export type PageChangedEvent = Extract<AppEventBody, { type: 'PageChanged' }>;

/**
 * Classifies a page URL.
 *
 * Returns `{ kind: 'watch', videoId }` only when all of these hold, and `{ kind: 'other' }`
 * otherwise, including for a URL that does not parse:
 * - the host is exactly `www.youtube.com` (the URL parser lowercases it; an explicit non-default
 *   port makes it a different host);
 * - the path is exactly `/watch`;
 * - the query has exactly one `v` parameter, and its decoded value matches `[A-Za-z0-9_-]+`.
 *
 * Other query parameters and the fragment are ignored. A URL with several `v` parameters is
 * classified as other, because which video it identifies is ambiguous and loading captions for the
 * wrong video would show signing for different speech.
 */
export function classifyPage(url: string): PageContext {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return { kind: 'other' };
  }
  if (parsed.host !== WATCH_HOST || parsed.pathname !== WATCH_PATH) {
    return { kind: 'other' };
  }
  const values = parsed.searchParams.getAll('v');
  const videoId = values.length === 1 ? values[0] : undefined;
  if (videoId === undefined || !VIDEO_ID.test(videoId)) {
    return { kind: 'other' };
  }
  return { kind: 'watch', videoId };
}

/** True when both values describe the same page: both other, or both a Watch_Page for the same video ID. */
export function samePageContext(a: PageContext, b: PageContext): boolean {
  if (a.kind === 'other' || b.kind === 'other') {
    return a.kind === b.kind;
  }
  // Video IDs are case-sensitive.
  return a.videoId === b.videoId;
}

/**
 * Classifies `url` and returns a `PageChanged` event only when the result differs from `prev`.
 * Returns `null` for duplicate signals, same-video repeats (including changes to other query
 * parameters or the fragment), and moves between two other pages.
 */
export function nextPageContext(prev: PageContext, url: string): PageChangedEvent | null {
  const page = classifyPage(url);
  return samePageContext(prev, page) ? null : { type: 'PageChanged', page };
}
