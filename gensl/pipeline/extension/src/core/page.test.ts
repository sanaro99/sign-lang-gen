/**
 * Unit tests for Watch_Page classification and navigation de-duplication (tasks 2.1 and 2.2).
 *
 * Requirements 1.1 and 1.4: the enable control and the Overlay exist only on Watch_Pages, so
 * `classifyPage` must return `watch` only for host `www.youtube.com`, path exactly `/watch`, and
 * exactly one `v` parameter whose decoded value matches `[A-Za-z0-9_-]+`.
 *
 * All URLs are synthetic and every video ID is fake and longer than 11 characters, so none can be
 * a real YouTube video ID. Nothing here contacts youtube.com: `classifyPage` only parses strings.
 */
import { describe, expect, it } from 'vitest';
import { classifyPage, nextPageContext, samePageContext } from './page';
import type { PageContext } from './types';

const FAKE_ID = 'FAKE_fixture_01';
const OTHER_ID = 'FAKE_fixture_02';
const WATCH = 'https://www.youtube.com/watch';

const OTHER: PageContext = { kind: 'other' };
const watchPage = (videoId: string): PageContext => ({ kind: 'watch', videoId });

describe('classifyPage: Watch_Pages', () => {
  it.each([
    ['a valid v', `${WATCH}?v=${FAKE_ID}`, FAKE_ID],
    ['v using every allowed character class', `${WATCH}?v=FAKE-fixture_09azAZ`, 'FAKE-fixture_09azAZ'],
    ['a long v (no length limit)', `${WATCH}?v=FAKE_${'x'.repeat(200)}`, `FAKE_${'x'.repeat(200)}`],
    ['a v whose case is preserved', `${WATCH}?v=fake_FIXTURE_01`, 'fake_FIXTURE_01'],
    ['a percent-encoded v that decodes to allowed characters', `${WATCH}?v=FAKE%5Ffixture_01`, FAKE_ID],
    ['an upper-case host (the parser lowercases it)', `https://WWW.YouTube.COM/watch?v=${FAKE_ID}`, FAKE_ID],
    ['the explicit default port 443', `https://www.youtube.com:443/watch?v=${FAKE_ID}`, FAKE_ID],
    ['http (the protocol is not checked)', `http://www.youtube.com/watch?v=${FAKE_ID}`, FAKE_ID],
  ])('returns watch for %s', (_label, url, videoId) => {
    expect(classifyPage(url)).toEqual(watchPage(videoId));
  });
});

describe('classifyPage: extra query parameters and fragments are ignored', () => {
  it.each([
    ['a timestamp after v', `${WATCH}?v=${FAKE_ID}&t=30s`],
    ['v between playlist parameters', `${WATCH}?list=FAKE_playlist_01&v=${FAKE_ID}&index=2`],
    ['tracking parameters around v', `${WATCH}?feature=share&v=${FAKE_ID}&pp=FAKE_tracking_01`],
    ['a parameter whose name only starts with v', `${WATCH}?v=${FAKE_ID}&vq=hd1080`],
    ['a trailing ampersand', `${WATCH}?v=${FAKE_ID}&`],
    ['a fragment', `${WATCH}?v=${FAKE_ID}#t=30`],
    ['an empty fragment', `${WATCH}?v=${FAKE_ID}#`],
    ['a fragment that names another video', `${WATCH}?v=${FAKE_ID}#v=${OTHER_ID}`],
    ['extra parameters and a fragment together', `${WATCH}?v=${FAKE_ID}&t=1m5s&list=FAKE_playlist_01#comments`],
  ])('returns watch with the v value for %s', (_label, url) => {
    expect(classifyPage(url)).toEqual(watchPage(FAKE_ID));
  });
});

describe('classifyPage: /watch without a usable v', () => {
  it.each([
    ['no query', WATCH],
    ['an empty query', `${WATCH}?`],
    ['other parameters only', `${WATCH}?list=FAKE_playlist_01&index=2`],
    ['v only in the fragment', `${WATCH}#v=${FAKE_ID}`],
    ['an upper-case parameter name V', `${WATCH}?V=${FAKE_ID}`],
    ['v with no equals sign', `${WATCH}?v`],
    ['an empty v', `${WATCH}?v=`],
  ])('returns other for %s', (_label, url) => {
    expect(classifyPage(url)).toEqual(OTHER);
  });
});

describe('classifyPage: invalid v values', () => {
  it.each([
    ['a dot', `${WATCH}?v=FAKE.fixture_01`],
    ['a slash', `${WATCH}?v=FAKE/fixture_01`],
    ['a percent-encoded space', `${WATCH}?v=FAKE%20fixture_01`],
    ['a plus sign (decodes to a space)', `${WATCH}?v=FAKE+fixture_01`],
    ['a percent-encoded newline', `${WATCH}?v=FAKE_fixture_01%0A`],
    ['a percent-encoded NUL', `${WATCH}?v=FAKE_fixture_01%00`],
    ['a malformed percent escape', `${WATCH}?v=FAKE%ZZfixture_01`],
    ['a non-ASCII letter', `${WATCH}?v=FAKE_fixt\u00fcre_01`],
    ['two different v parameters', `${WATCH}?v=${FAKE_ID}&v=${OTHER_ID}`],
    ['the same v parameter twice', `${WATCH}?v=${FAKE_ID}&v=${FAKE_ID}`],
    ['a valid v followed by an empty v', `${WATCH}?v=${FAKE_ID}&v=`],
  ])('returns other for a v with %s', (_label, url) => {
    expect(classifyPage(url)).toEqual(OTHER);
  });
});

describe('classifyPage: pages that are not Watch_Pages', () => {
  it.each([
    // Shorts and embeds, including ones that also carry a v parameter.
    ['Shorts', `https://www.youtube.com/shorts/${FAKE_ID}`],
    ['Shorts with a v parameter', `https://www.youtube.com/shorts/${FAKE_ID}?v=${FAKE_ID}`],
    ['an embed', `https://www.youtube.com/embed/${FAKE_ID}`],
    ['an embed with a v parameter', `https://www.youtube.com/embed/${FAKE_ID}?v=${FAKE_ID}`],
    ['a privacy-enhanced embed', `https://www.youtube-nocookie.com/embed/${FAKE_ID}`],
    // Other hosts that serve watch URLs.
    ['m.youtube.com', `https://m.youtube.com/watch?v=${FAKE_ID}`],
    ['music.youtube.com', `https://music.youtube.com/watch?v=${FAKE_ID}`],
    ['youtube.com without www', `https://youtube.com/watch?v=${FAKE_ID}`],
    ['the youtu.be short link', `https://youtu.be/${FAKE_ID}`],
    ['a look-alike host', `https://www.youtube.com.example.test/watch?v=${FAKE_ID}`],
    ['a trailing-dot host', `https://www.youtube.com./watch?v=${FAKE_ID}`],
    ['a non-default port', `https://www.youtube.com:8080/watch?v=${FAKE_ID}`],
    // Paths other than exactly /watch.
    ['/watch/', `https://www.youtube.com/watch/?v=${FAKE_ID}`],
    ['/watch/ with a further segment', `https://www.youtube.com/watch/${FAKE_ID}`],
    ['an upper-case path /WATCH', `https://www.youtube.com/WATCH?v=${FAKE_ID}`],
    ['the home page', 'https://www.youtube.com/'],
    ['search results', 'https://www.youtube.com/results?search_query=FAKE_query_01'],
    ['a channel page with a v parameter', `https://www.youtube.com/@FAKE_channel_01?v=${FAKE_ID}`],
    // Strings that are not absolute URLs.
    ['a relative URL', `/watch?v=${FAKE_ID}`],
    ['an empty string', ''],
    ['an unparsable URL', 'not a url'],
  ])('returns other for %s', (_label, url) => {
    expect(classifyPage(url)).toEqual(OTHER);
  });
});

describe('samePageContext', () => {
  it('treats two other pages as the same', () => {
    expect(samePageContext(OTHER, OTHER)).toBe(true);
  });

  it('treats a Watch_Page and an other page as different, in either order', () => {
    expect(samePageContext(watchPage(FAKE_ID), OTHER)).toBe(false);
    expect(samePageContext(OTHER, watchPage(FAKE_ID))).toBe(false);
  });

  it('compares video IDs exactly and case-sensitively', () => {
    expect(samePageContext(watchPage(FAKE_ID), watchPage(FAKE_ID))).toBe(true);
    expect(samePageContext(watchPage(FAKE_ID), watchPage(OTHER_ID))).toBe(false);
    expect(samePageContext(watchPage(FAKE_ID), watchPage(FAKE_ID.toLowerCase()))).toBe(false);
  });
});

describe('nextPageContext', () => {
  it('returns PageChanged when the PageContext value changes', () => {
    expect(nextPageContext(OTHER, `${WATCH}?v=${FAKE_ID}`)).toEqual({
      type: 'PageChanged',
      page: watchPage(FAKE_ID),
    });
    expect(nextPageContext(watchPage(FAKE_ID), `${WATCH}?v=${OTHER_ID}`)).toEqual({
      type: 'PageChanged',
      page: watchPage(OTHER_ID),
    });
    expect(nextPageContext(watchPage(FAKE_ID), 'https://www.youtube.com/')).toEqual({
      type: 'PageChanged',
      page: OTHER,
    });
  });

  it('returns PageChanged to other when a Watch_Page navigates to Shorts or to an ambiguous v', () => {
    const toOther = { type: 'PageChanged', page: OTHER };
    expect(nextPageContext(watchPage(FAKE_ID), `https://www.youtube.com/shorts/${FAKE_ID}`)).toEqual(toOther);
    expect(nextPageContext(watchPage(FAKE_ID), `${WATCH}?v=${FAKE_ID}&v=${OTHER_ID}`)).toEqual(toOther);
  });

  it('returns PageChanged for a video ID that differs only in case', () => {
    expect(nextPageContext(watchPage(FAKE_ID), `${WATCH}?v=${FAKE_ID.toLowerCase()}`)).toEqual({
      type: 'PageChanged',
      page: watchPage(FAKE_ID.toLowerCase()),
    });
  });

  it.each([
    ['a duplicate signal for the same URL', `${WATCH}?v=${FAKE_ID}`],
    ['a different t parameter', `${WATCH}?v=${FAKE_ID}&t=90s`],
    ['a different fragment', `${WATCH}?v=${FAKE_ID}&t=10s#comments`],
    ['reordered extra parameters', `${WATCH}?list=FAKE_playlist_01&v=${FAKE_ID}&t=10s`],
  ])('returns null for a same-video URL with %s', (_label, url) => {
    // `prev` is a value, not a URL, so only the classified video ID matters.
    expect(nextPageContext(watchPage(FAKE_ID), url)).toBeNull();
  });

  it('returns null when moving between two other pages', () => {
    expect(nextPageContext(OTHER, 'https://www.youtube.com/results?search_query=FAKE_query_01')).toBeNull();
    expect(nextPageContext(OTHER, `https://www.youtube.com/shorts/${FAKE_ID}`)).toBeNull();
    expect(nextPageContext(OTHER, `https://m.youtube.com/watch?v=${FAKE_ID}`)).toBeNull();
  });

  it('emits one event per real change across a sequence of navigation signals', () => {
    const signals = [
      `${WATCH}?v=${FAKE_ID}`,
      `${WATCH}?v=${FAKE_ID}`, // duplicate signal (for example popstate and the URL poll)
      `${WATCH}?v=${FAKE_ID}&t=42s`, // same video, new timestamp
      `${WATCH}?v=${FAKE_ID}#comments`, // same video, new fragment
      `${WATCH}?v=${OTHER_ID}`,
      'https://www.youtube.com/',
      `https://www.youtube.com/shorts/${FAKE_ID}`, // other to other
      `${WATCH}?v=${FAKE_ID}`,
    ];
    let current: PageContext = OTHER;
    const events: PageContext[] = [];
    for (const url of signals) {
      const event = nextPageContext(current, url);
      if (event !== null) {
        events.push(event.page);
        current = event.page;
      }
    }
    expect(events).toEqual([watchPage(FAKE_ID), watchPage(OTHER_ID), OTHER, watchPage(FAKE_ID)]);
  });
});
