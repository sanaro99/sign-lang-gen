/**
 * Ports between the functional core and replaceable adapters (design: "SigningRenderer port" and
 * "Caption pipeline > CaptionSource port"). Interfaces only, no runtime code.
 *
 * No gloss-to-visible-signing renderer was found or provided in the source inspected. Until the
 * U1 decision is confirmed (task 28), the default renderer is the NullRenderer (task 15.1):
 * `kind: 'none'`, `mediaSource: null`, `describe()` returns null, nothing is sent, and the signing
 * line shows "Signing renderer unavailable". The dev-only PlaceholderRenderer produces media
 * labeled "Placeholder, not signing". Gloss text, Placeholder content, and canned clips are never
 * displayed as signing.
 */
import type {
  CaptionTrack,
  MediaErrorCategory,
  MediaSource,
  Ms,
  Provenance,
  Recipient,
  RendererKind,
} from './types';

/** Turns the gloss of one Caption_Sentence into visible Signing_Media. */
export interface SigningRenderer {
  readonly id: string;
  readonly kind: RendererKind;
  /** Null only for the null renderer. */
  readonly mediaSource: MediaSource | null;
  /** The recipient for the disclosure. Null if the renderer sends nothing off the page. */
  describe(): Recipient | null;
  /** Rejects when `signal` aborts. A server-side part, if any, keeps provider keys out of the extension. */
  render(req: RenderRequest, signal: AbortSignal): Promise<RenderResult>;
}

export interface RenderRequest {
  sessionKey: string;
  sentenceIndex: number;
  /** Gloss from the Generation_Service. Renderer input only. It is never displayed as signing. */
  gloss: string;
  /** `endMs − startMs` of the Caption_Sentence. */
  sentenceSpanMs: Ms;
}

export interface RenderResult {
  media: SigningMedia;
  /** States the Media_Source and method. The Overlay labels the media from this value. */
  provenance: Provenance;
}

/**
 * One rendered Signing_Media item. The sync engine drives it through these methods only. It is
 * never the YouTube video element.
 */
export interface SigningMedia {
  readonly durationMs: Ms;
  /** Width divided by height. */
  readonly aspectRatio: number;
  attach(container: HTMLElement): void;
  seek(positionMs: Ms): void;
  play(): void;
  pause(): void;
  setRate(rate: number): void;
  positionMs(): Ms;
  dispose(): void;
  onError(cb: (category: MediaErrorCategory) => void): void;
}

/**
 * Supplies the Caption_Track of a video. The proposed `DemoFileCaptionSource` (task 13.1) reads
 * bundled WebVTT files listed in `supported-videos.json`, never contacts YouTube, and never reports
 * a change during playback.
 */
export interface CaptionSource {
  /** Resolves null when the video has no usable track: no listed file, or a file that fails to parse. */
  load(videoId: string): Promise<CaptionTrack | null>;
  /**
   * Calls `listener` when the track of `videoId` may have changed. The caller loads it again and
   * re-evaluates availability (Requirement 4.8). Returns a function that removes the listener.
   */
  onChange(listener: (videoId: string) => void): () => void;
}
