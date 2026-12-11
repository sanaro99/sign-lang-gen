/**
 * Data model, application state, events, and effects of the extension's functional core.
 *
 * Types only, no runtime code. The first section follows design.md, "Data Models > Extension
 * (TypeScript)". The later sections add the types that the reducer (task 11.1) and the pure
 * derivations work on: `AppState`, `AppEvent`, `Effect`, the runtime message union, and the
 * supporting types they need. Those later sections are proposals that the implementing tasks may
 * refine.
 *
 * Boundaries these types keep:
 * - Gloss text is not signing. Gloss strings live only in job states, render requests, and the
 *   optional gloss panel. Displayed signing is always a `SigningMedia` item from a
 *   `SigningRenderer` (see `ports.ts`).
 * - No `Effect` plays, pauses, seeks, or changes the rate of the YouTube video, and none writes to
 *   Player_Controls. Media effects act only on Signing_Media and the renderer port.
 * - The worker messages front the design's proposed v0 Generation_Service contract. No
 *   Generation_Service, renderer, endpoint, or deployment exists.
 *
 * Naming note: `MediaSource` below is the Media_Source category ('generated' | 'placeholder'). It
 * shadows the DOM `MediaSource` class inside modules that import it. A module that uses the name
 * without importing it gets the DOM class instead, so always import it from here.
 */
import type { RenderRequest, RenderResult, SigningMedia } from './ports';

// =================================================================================================
// Data model (design: Data Models > Extension)
// =================================================================================================

/** Video time in floating-point milliseconds. */
export type Ms = number;

/** One entry of `supported-videos.json`. */
export interface SupportedVideo {
  videoId: string;
  title: string;
  /** Path of the WebVTT file inside the extension bundle. */
  captionFile: string;
  captionLanguage: string;
  captionKind: 'manual' | 'auto';
  expectedDurationMs?: Ms;
}

/** One timed unit of a Caption_Track. */
export interface CaptionSegment {
  startMs: Ms;
  endMs: Ms;
  text: string;
}

/** Timed caption text for one video. In the demo it always comes from a bundled file. */
export interface CaptionTrack {
  videoId: string;
  language: string;
  kind: 'manual' | 'auto' | 'unknown';
  source: 'demo_file';
  segments: CaptionSegment[];
}

/** A sentence assembled from normalized Caption_Segments. The input of one generation request. */
export interface CaptionSentence {
  /** Position in the video's sentence list: 0..n-1, contiguous. */
  index: number;
  text: string;
  /** Half-open span `[startMs, endMs)` with `startMs < endMs`. */
  startMs: Ms;
  endMs: Ms;
  /** First and last normalized segment that supplied this sentence's text. */
  segmentRange: [first: number, last: number];
}

/** Read-only observation of the YouTube video (PlayerObserver, task 16.2). */
export interface PlaybackState {
  timeMs: Ms;
  paused: boolean;
  rate: number;
  buffering: boolean;
  seeking: boolean;
  adPlaying: boolean;
  ended: boolean;
  /** `performance.now()` timeline, the same clock as `AppEvent.atMs`. */
  observedAt: DOMHighResTimeStamp;
}

export type FailureCategory =
  | 'network'
  | 'service'
  | 'empty_gloss'
  | 'truncated'
  | 'renderer'
  | 'media_network'
  | 'media_not_found'
  | 'media_format'
  | 'budget'
  | 'config';

/**
 * Generation state of one Caption_Sentence. Only `ready` holds Signing_Media. `failed` holds no
 * gloss and no media, so a failed outcome can never be displayed.
 */
export type SentenceJob =
  | { state: 'idle' }
  | { state: 'queued' }
  | { state: 'glossing'; requestId: string }
  | { state: 'rendering'; requestId: string; gloss: string }
  | { state: 'ready'; gloss: string; media: SigningMedia; provenance: Provenance; readyAt: number }
  | { state: 'failed'; stage: 'gloss' | 'render' | 'media'; category: FailureCategory };

/** Generation state for one video. Replaced, never reused, on teardown. */
export interface VideoSession {
  /** Unique per session. Stamps every request, so results for an old session can be dropped. */
  key: string;
  /** Kept in the content script only. It is never sent to the Generation_Service. */
  videoId: string;
  /** Set once the proposed Generation_Service has opened a session for these sentences. */
  serviceSessionId?: string;
  /**
   * True while the service session was opened by the automatic `session_not_found` recreation
   * (store, task 11.1). A second loss of that service session then fails instead of recreating
   * again. A retry activation that reopens the service session clears it.
   */
  serviceRecreated?: boolean;
  sentences: CaptionSentence[];
  /** `jobs[i]` belongs to `sentences[i]`. */
  jobs: SentenceJob[];
  /** Time the first Signing_Media became ready (`performance.now()` timeline). */
  firstReadyAt?: number;
}

/** Media_Source category of displayed Overlay content. */
export type MediaSource = 'generated' | 'placeholder';

export interface Provenance {
  mediaSource: MediaSource;
  method: ProvenanceMethod;
  /** Visible Media_Source label, for example "Placeholder, not signing". */
  label: string;
  attribution?: string;
  fingerspelled?: number;
  missing?: number;
}

export type DataCategory = 'caption_text' | 'gloss_from_captions';

/** A service named in the disclosure. Locations are declarations by the operator's configuration. */
export interface Recipient {
  role: 'generation_service' | 'model_provider' | 'signing_renderer';
  name: string;
  origin?: string;
  model?: string;
  declaredLocation: 'this_device' | 'remote';
  receives: DataCategory[];
}

export interface Disclosure {
  recipients: Recipient[];
  /** True only when every recipient declares `this_device`. */
  allOnDevice: boolean;
  /** SHA-256 of the canonical recipient and data-category JSON (task 9.1). */
  fingerprint: string;
}

export interface ConsentRecord {
  fingerprint: string;
  decision: 'accepted' | 'declined';
}

/** CSS pixels in viewport coordinates. */
export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Everything the extension writes to `chrome.storage.local`. No video IDs, viewing history,
 * account identity, or credentials (Requirement 10.9).
 */
export interface StoredSettings {
  enabled: boolean;
  geometry?: Rect;
  consent?: ConsentRecord;
  showGlossText: boolean;
}

/** Caption line of the Status_Region. */
export type CaptionStatusId =
  | 'checking'
  | 'captions_found'
  | 'no_captions'
  | 'not_supported'
  | 'language_unsupported'
  | 'live_unsupported';

/** Signing line of the Status_Region. */
export type SigningStatusId =
  | 'internal_error'
  | 'renderer_unavailable'
  | 'consent_declined'
  | 'awaiting_consent'
  | 'ad_playing'
  | 'buffering'
  | 'generation_failed'
  | 'media_failed_network'
  | 'media_failed_not_found'
  | 'media_failed_format'
  | 'loading'
  | 'still_preparing'
  | 'not_ready_sentence'
  | 'ready'
  | 'fullscreen_unavailable';

export interface StatusModel {
  caption: CaptionStatusId;
  /** Null unless `caption` is `captions_found`. */
  signing: SigningStatusId | null;
  activity: 'generating' | null;
  retry: RetryTarget | null;
  languageLabel: 'ASL';
}

export type RetryTarget =
  | { kind: 'gloss' | 'render' | 'media'; sentenceIndex: number }
  | { kind: 'service' };

// =================================================================================================
// Supporting types for state, events, and effects
// =================================================================================================

/** Result of `classifyPage(url)` (task 2.1). */
export type PageContext = { kind: 'watch'; videoId: string } | { kind: 'other' };

/** `SigningRenderer.kind`. `none` is the NullRenderer, the default in both flavors. */
export type RendererKind = 'none' | 'lexicon_pose' | 'lexicon_clips' | 'avatar' | 'synthesis' | 'external' | 'placeholder';

/** `Provenance.method`: every renderer kind except the null renderer. */
export type ProvenanceMethod = Exclude<RendererKind, 'none'>;

/** Plain-data description of the selected renderer, kept in state instead of the renderer object. */
export interface RendererInfo {
  id: string;
  kind: RendererKind;
  /** Null only for the null renderer. */
  mediaSource: MediaSource | null;
  /** `SigningRenderer.describe()`. Null when the renderer sends nothing off the page. */
  recipient: Recipient | null;
}

/** Categories reported by `SigningMedia.onError`. */
export type MediaErrorCategory = 'network' | 'not_found' | 'unsupported_format';

export interface Size {
  width: number;
  height: number;
}

/** Layout read from the Watch_Page (`youtubeDom.ts`, read-only). Rectangles use viewport coordinates. */
export interface PlayerLayout {
  viewport: Size;
  /** `#movie_player`, or null when not found. */
  playerRect: Rect | null;
  /** The controls bar, or null when not found (a bottom band is reserved instead). */
  controlsRect: Rect | null;
  /** The visible caption window, or null when no caption is visible. */
  captionRect: Rect | null;
  fullscreen: boolean;
}

/** Video facts that caption availability needs. */
export interface VideoInfo {
  /** Null while the duration is unknown. */
  durationMs: Ms | null;
  /** Live stream or premiere, by the PlayerObserver heuristic. */
  live: boolean;
}

/**
 * Reply to `loadCaptions`. `track` is null when the listed caption file is missing or fails to
 * parse. Availability (task 4.2) is evaluated from this value and `VideoInfo`.
 */
export type CaptionLookup =
  | { kind: 'not_supported' }
  | { kind: 'supported'; track: CaptionTrack | null };

export type CaptionLoadState =
  | { phase: 'idle' }
  | { phase: 'loading'; requestId: string }
  | { phase: 'loaded'; lookup: CaptionLookup };

/** Error categories of the proposed contract v0 error body. */
export type ServiceErrorCategory =
  | 'invalid_request'
  | 'forbidden_origin'
  | 'session_not_found'
  | 'session_closed'
  | 'budget_exceeded'
  | 'model_provider_error'
  | 'model_provider_timeout'
  | 'config_error'
  | 'internal';

/** Why a worker call failed, as reported back to the content script. */
export type CallFailure =
  /** The service answered with a contract v0 error body. */
  | { kind: 'service'; category: ServiceErrorCategory; retryable: boolean }
  /** `fetch` rejected, the connection was refused, the message port closed, or no reply came in time. */
  | { kind: 'network' }
  /** The response did not decode (Property 27). Never yields a `ready` job. */
  | { kind: 'malformed' }
  /** The demo flavor refused a service that reports `mode: "stub"`. */
  | { kind: 'stub_refused' }
  /** The egress gate refused a caption-bearing call. Nothing was sent. */
  | { kind: 'consent_blocked' }
  /** The extension aborted the call (seek or teardown). */
  | { kind: 'aborted' };

/**
 * Reply to `gloss`, decoded from `GlossOutcome` or an error body. Only `ok` carries gloss text, so
 * `empty_gloss`, `truncated`, and errors cannot lead to a render request.
 */
export type GlossReply =
  | { outcome: 'ok'; gloss: string }
  | { outcome: 'empty_gloss' }
  | { outcome: 'truncated' }
  | { outcome: 'error'; failure: CallFailure };

/** Progress of opening the service session. `open` means `VideoSession.serviceSessionId` is set. */
export type ServiceSessionState =
  | { phase: 'none' }
  | { phase: 'opening'; requestId: string }
  | { phase: 'open' }
  | { phase: 'failed'; failure: CallFailure };

export type DisclosureState =
  | { phase: 'none' }
  | { phase: 'loading'; requestId: string }
  | { phase: 'ready'; disclosure: Disclosure }
  | { phase: 'failed'; failure: CallFailure };

/**
 * What the Signing_Media display does for the current Playback_State, computed by `computeSync`
 * (task 6.1). It names at most one Signing_Media item, never contains gloss text, and acts only on
 * Signing_Media, never on the YouTube video.
 */
export type SyncCommand =
  /** Ad, buffering, or seeking: pause the displayed media, if any, at its current position. */
  | { kind: 'hold' }
  /**
   * Show the ready media of `sentenceIndex` at `positionMs = t − start`, playing exactly when the
   * video plays, at the video rate.
   */
  | { kind: 'show'; sentenceIndex: number; media: SigningMedia; positionMs: Ms; playing: boolean; rate: number }
  /**
   * Show no media.
   * - `no_sentence`: no display sentence at `t` (before the first, in a gap the U11 overflow policy
   *   does not cover, or after the last).
   * - `not_ready`: `t` is inside a sentence whose job is not `ready` (`not_ready_sentence`).
   * - `media_ended`: the sentence's media is ready but `t − start ≥ durationMs`.
   */
  | { kind: 'empty'; reason: 'no_sentence' | 'not_ready' | 'media_ended' };

// =================================================================================================
// Runtime messages from the content script to the service worker
// =================================================================================================

/** Fields every runtime message carries. All payloads are JSON-serializable. */
export interface MessageEnvelope {
  sessionKey: string;
  requestId: string;
}

/** Sentence text uploaded at session creation. No YouTube video ID is sent. */
export interface SessionSentence {
  index: number;
  text: string;
}

/** Runtime messages (design: Data Models). Codecs arrive in task 10.1. */
export type WorkerRequest =
  /** Read the bundled caption file for a video. Stays inside the extension. */
  | (MessageEnvelope & { kind: 'loadCaptions'; videoId: string })
  /** `GET /v0/info` (no caption data) plus the renderer's recipient, for the disclosure. */
  | (MessageEnvelope & { kind: 'getDisclosure'; renderer: Recipient | null })
  /** Caption-bearing. `POST /v0/sessions`. */
  | (MessageEnvelope & { kind: 'createSession'; sentences: SessionSentence[] })
  /** Caption-bearing. Names exactly one Caption_Sentence (Requirement 5.5). */
  | (MessageEnvelope & { kind: 'gloss'; serviceSessionId: string; sentenceIndex: number })
  /**
   * Caption-bearing. Sent only by a renderer adapter that needs the network (U1 candidate, gated at
   * task 28). The reducer requests renders through the `startRender` media effect instead.
   */
  | (MessageEnvelope & { kind: 'render'; sentenceIndex: number; gloss: string })
  | (MessageEnvelope & { kind: 'abort'; targetRequestIds: string[] })
  | (MessageEnvelope & { kind: 'abortAll' })
  /** `DELETE /v0/sessions/{id}`, best effort. */
  | (MessageEnvelope & { kind: 'closeSession'; serviceSessionId: string });

export type WorkerRequestKind = WorkerRequest['kind'];

/** Message kinds the egress gate allows only after consent for the current fingerprint. */
export type CaptionBearingKind = Extract<WorkerRequestKind, 'createSession' | 'gloss' | 'render'>;

// =================================================================================================
// Application state
// =================================================================================================

/**
 * State of the content script's store. `reduce(state, event)` (task 11.1) returns the next value.
 * Teardown replaces `session` and resets `service` and `loadingSince` together. Teardown for a
 * different video, or after disable, also resets `captions`, `availability`, and `disclosure`.
 * Teardown that keeps the same video (consent changes, an unexpected error, availability leaving
 * `captions_found`) keeps loaded captions and their sentences, with every job `idle`. See
 * `store.ts`.
 */
export interface AppState {
  /**
   * Random per content-script instance. With `nextId` it builds session keys and request IDs, so
   * the reducer stays pure and IDs stay unique across tabs that share one service worker.
   */
  idPrefix: string;
  nextId: number;
  page: PageContext;
  settings: StoredSettings;
  renderer: RendererInfo;
  playback: PlaybackState | null;
  video: VideoInfo | null;
  layout: PlayerLayout | null;
  /** Current Overlay rectangle after `constrainRect`, or null before the first placement. */
  geometry: Rect | null;
  /** Exists only while the page is a Watch_Page and the Overlay is enabled. */
  session: VideoSession | null;
  captions: CaptionLoadState;
  /** Result of the availability evaluation (task 4.2), re-run whenever its inputs change. */
  availability: CaptionStatusId;
  service: ServiceSessionState;
  disclosure: DisclosureState;
  disclosureOpen: boolean;
  /** Start of the current loading period, for "Still preparing" after 5 s (S5). Null when idle. */
  loadingSince: number | null;
  /** U5 fallback: the Overlay could not be shown in fullscreen. */
  fullscreenUnavailable: boolean;
  /** An unexpected error was caught by the error boundary. */
  internalError: boolean;
}

// =================================================================================================
// Events
// =================================================================================================

/**
 * An event before the shell stamps it with `atMs`. Pure helpers such as `nextPageContext`
 * (task 2.1) return this form.
 */
export type AppEventBody =
  // Page, settings, and storage
  /** The PageContext value changed. Duplicate and same-value signals are filtered before dispatch. */
  | { type: 'PageChanged'; page: PageContext }
  /** Settings restored at startup, or the defaults when storage failed. */
  | { type: 'SettingsLoaded'; settings: StoredSettings }
  /** `storage.onChanged` reported a different consent record, for example a withdrawal in another tab. */
  | { type: 'StoredConsentChanged'; consent: ConsentRecord | null }
  // Viewer actions in the toggle or the Overlay
  | { type: 'EnableActivated' }
  | { type: 'DisableActivated' }
  /** Pointer drop, or a keyboard move or resize. The reducer constrains the rectangle. */
  | { type: 'GeometryRequested'; desired: Rect }
  /** One activation repeats the failed operation once. */
  | { type: 'RetryActivated'; target: RetryTarget }
  /** "Review caption sending" in the settings menu. */
  | { type: 'DisclosureReviewRequested' }
  /** The disclosure dialog closed without a decision. */
  | { type: 'DisclosureDismissed' }
  /** Dispatched only for trusted events. `fingerprint` is that of the disclosure the viewer saw. */
  | { type: 'ConsentAccepted'; fingerprint: string }
  /** Dispatched only for trusted events. */
  | { type: 'ConsentDeclined'; fingerprint: string }
  /** "Withdraw caption consent". Dispatched only for trusted events. */
  | { type: 'ConsentWithdrawn' }
  /** "Show gloss text". */
  | { type: 'GlossTextToggled'; show: boolean }
  /** Escape while a control in the Overlay has focus. */
  | { type: 'PlayerFocusRequested' }
  // Read-only observations of the Watch_Page
  | { type: 'PlaybackChanged'; playback: PlaybackState }
  /** Null when the video element is not found. */
  | { type: 'VideoInfoChanged'; video: VideoInfo | null }
  /** Window resize, player resize, theater mode, fullscreen change, or caption window change. */
  | { type: 'LayoutChanged'; layout: PlayerLayout }
  | { type: 'FullscreenPlacementFailed' }
  // Captions
  | { type: 'CaptionsLoaded'; sessionKey: string; requestId: string; lookup: CaptionLookup }
  /** A `CaptionSource` reported a change, so availability is evaluated again (Requirement 4.8). */
  | { type: 'CaptionTrackChanged'; videoId: string }
  // Worker replies. Every reply carries the session key of its request.
  | { type: 'DisclosureLoaded'; sessionKey: string; requestId: string; disclosure: Disclosure }
  | { type: 'DisclosureFailed'; sessionKey: string; requestId: string; failure: CallFailure }
  | { type: 'ServiceSessionOpened'; sessionKey: string; requestId: string; serviceSessionId: string }
  | { type: 'ServiceSessionFailed'; sessionKey: string; requestId: string; failure: CallFailure }
  | { type: 'GlossCompleted'; sessionKey: string; requestId: string; sentenceIndex: number; reply: GlossReply }
  // Renderer port and Signing_Media
  | { type: 'RenderSucceeded'; sessionKey: string; requestId: string; sentenceIndex: number; result: RenderResult }
  | {
      type: 'RenderFailed';
      sessionKey: string;
      requestId: string;
      sentenceIndex: number;
      reason: 'error' | 'timeout' | 'aborted';
    }
  | { type: 'MediaFailed'; sessionKey: string; sentenceIndex: number; category: MediaErrorCategory }
  // Error boundary (effects and message handlers). Carries no text, so no caption or gloss is logged.
  | { type: 'UnexpectedError' };

/** Input of `reduce`. `atMs` uses the `performance.now()` timeline of the content script. */
export type AppEvent = AppEventBody & { atMs: number };

export type AppEventType = AppEvent['type'];

// =================================================================================================
// Effects
// =================================================================================================
//
// `planEffects(prev, next, event)` (task 11.1) returns these values and the effect runner
// (task 18.1) applies them. There is deliberately no effect that plays, pauses, seeks, or changes
// the rate of the YouTube video, and none that writes to Player_Controls (Requirements 1.6 and
// 8.3, Property 7). `types.test.ts` pins the exact list of effect tags and fields; adding one needs
// a review against that rule.

/** Create or remove the closed Shadow DOM hosts. Their content comes from `deriveView`. */
export type OverlayEffect =
  | { type: 'mountToggle' }
  | { type: 'unmountToggle' }
  | { type: 'mountOverlay' }
  | { type: 'unmountOverlay' };

/** Send one runtime message to the extension service worker. */
export type WorkerEffect = { type: 'sendWorkerMessage'; message: WorkerRequest };

/** Act on Signing_Media and the SigningRenderer port only. */
export type MediaEffect =
  /** Call `SigningRenderer.render(request, signal)`, keeping the abort controller under `requestId`. */
  | { type: 'startRender'; requestId: string; request: RenderRequest }
  | { type: 'abortRenders'; sessionKey: string; requestIds: string[] }
  | { type: 'abortAllRenders'; sessionKey: string }
  /** Apply a sync command to this session's Signing_Media (swap, drift seek, rate, play or pause). */
  | { type: 'syncSigningMedia'; sessionKey: string; command: SyncCommand }
  /** Detach and dispose Signing_Media items, for example on teardown or for a stale result. */
  | { type: 'disposeMedia'; media: SigningMedia[] };

/** Write StoredSettings keys, and only those, to `chrome.storage.local`. */
export type StorageEffect = { type: 'saveSettings'; patch: Partial<StoredSettings> };

/**
 * Move keyboard focus. `player` focuses `#movie_player`, falling back to the video element
 * (Requirement 6.8). It moves focus only and changes no playback state or Player_Controls.
 */
export type FocusTarget = 'player' | 'toggle' | 'disclosure';
export type FocusEffect = { type: 'focus'; target: FocusTarget };

export type Effect = OverlayEffect | WorkerEffect | MediaEffect | StorageEffect | FocusEffect;

export type EffectType = Effect['type'];
