/**
 * Disclosure, consent fingerprint, and the egress decision (task 9.1; Requirements 10.3, 10.4,
 * 10.5, 10.8, and 10.10). Design: "Consent gate and egress (service worker)".
 *
 * - The disclosure is built from the Generation_Service's `GET /v0/info` reply, which carries no
 *   caption data, and from `SigningRenderer.describe()`. It names the Generation_Service, each
 *   Model_Provider, and the Signing_Renderer, with the location each declares and the data each
 *   receives.
 * - Locations are declarations by the operator's configuration. Nothing here verifies them, and the
 *   disclosure text says so. "No data is sent off your device" appears only when every recipient
 *   declares `this_device`.
 * - The fingerprint is the SHA-256 (Web Crypto) of a canonical JSON form of the recipients and the
 *   data categories. Consent is bound to it, so a new, replaced, or changed recipient, or a change
 *   in the data sent, needs consent again (Requirement 10.10).
 * - `mayEgress` is the decision the worker's `egress.send` applies before any caption-bearing
 *   network call (task 13.3). It fails closed on anything it does not recognize.
 *
 * Everything here is pure except that hashing uses `crypto.subtle`, which is asynchronous.
 *
 * No Generation_Service, Model_Provider, Signing_Renderer, endpoint, or host exists. This module has
 * no default service, provider, model, renderer, or origin. Every name comes from the operator's
 * configuration at run time, and no model is assumed to be provisioned.
 */
import type {
  CaptionBearingKind,
  ConsentRecord,
  DataCategory,
  Disclosure,
  Recipient,
  RendererKind,
  WorkerRequestKind,
} from './types';

export type DeclaredLocation = Recipient['declaredLocation'];
export type RecipientRole = Recipient['role'];

// =================================================================================================
// Input from ServiceInfo (proposed contract v0)
// =================================================================================================

/** The Generation_Service as it describes itself in `ServiceInfo`. */
export interface DeclaredService {
  name: string;
  declaredLocation: DeclaredLocation;
  /**
   * Origin the worker called for `GET /v0/info`. It comes from build configuration, not from the
   * service's reply, so the worker adds it after decoding.
   */
  origin?: string;
  /** Categories the service declares beyond `caption_text`, which is always listed. */
  receives?: readonly DataCategory[];
}

/** One Model_Provider the service's Gloss_Library is configured to call. */
export interface DeclaredModelProvider {
  name: string;
  /** Required and non-empty. The service refuses to start without an explicit model (U7). */
  model: string;
  declaredLocation: DeclaredLocation;
  origin?: string;
  /** Categories the service declares beyond `caption_text`, which is always listed. */
  receives?: readonly DataCategory[];
}

/**
 * What `buildDisclosure` needs from the decoded `ServiceInfo`. The `ServiceInfo` decoder
 * (`codecs.ts`, task 10.1) owns the wire format. This is the subset the disclosure reads.
 */
export interface DisclosureServiceInfo {
  service: DeclaredService;
  /** Every Model_Provider that receives caption text through the service. May be empty, for example in stub mode. */
  modelProviders: readonly DeclaredModelProvider[];
}

/**
 * Categories each role receives at minimum, whatever it declares. They follow from the contract:
 * the extension uploads caption text to the Generation_Service, the service passes caption text to
 * the Model_Provider, and render requests carry gloss derived from caption text.
 */
const MINIMUM_RECEIVES: { readonly [R in RecipientRole]: readonly DataCategory[] } = {
  generation_service: ['caption_text'],
  model_provider: ['caption_text'],
  signing_renderer: ['gloss_from_captions'],
};

/** Thrown by `buildDisclosure` when a recipient cannot be named in the disclosure. Fails closed. */
export class DisclosureInputError extends Error {
  override readonly name = 'DisclosureInputError';
}

// =================================================================================================
// Disclosure
// =================================================================================================

/**
 * Builds the disclosure for the current configuration: the Generation_Service, each Model_Provider
 * in the order the service lists them, then the Signing_Renderer when `rendererRecipient` is not
 * null. Each recipient keeps its name, origin, model, and declared location, and lists its
 * declared categories plus the role minimum. Exact duplicates are listed once.
 *
 * Rejects with `DisclosureInputError` when a recipient has an empty name, a Model_Provider has an
 * empty model, or a declared location is not `this_device` or `remote`.
 */
export async function buildDisclosure(
  serviceInfo: DisclosureServiceInfo,
  rendererRecipient: Recipient | null,
): Promise<Disclosure> {
  const recipients = disclosureRecipients(serviceInfo, rendererRecipient);
  return {
    recipients,
    allOnDevice: allOnDevice(recipients),
    fingerprint: await fingerprint(recipients, dataCategories(recipients)),
  };
}

/** The recipient list of `buildDisclosure`, without hashing. Throws `DisclosureInputError`. */
export function disclosureRecipients(
  serviceInfo: DisclosureServiceInfo,
  rendererRecipient: Recipient | null,
): Recipient[] {
  const listed = [
    toRecipient('generation_service', serviceInfo.service),
    ...serviceInfo.modelProviders.map((provider) => toRecipient('model_provider', provider)),
    // The renderer's own `role` is ignored, so it is always listed as the Signing_Renderer.
    ...(rendererRecipient === null ? [] : [toRecipient('signing_renderer', rendererRecipient)]),
  ];
  const seen = new Set<string>();
  return listed.filter((recipient) => {
    const key = recipientKey(recipient);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function toRecipient(
  role: RecipientRole,
  source: {
    name: string;
    declaredLocation: DeclaredLocation;
    origin?: string | undefined;
    model?: string | undefined;
    receives?: readonly DataCategory[] | undefined;
  },
): Recipient {
  const label = ROLE_LABELS[role];
  if (typeof source.name !== 'string' || source.name.trim() === '') {
    throw new DisclosureInputError(`${label} has no name.`);
  }
  if (role === 'model_provider' && (typeof source.model !== 'string' || source.model.trim() === '')) {
    throw new DisclosureInputError(`${label} "${source.name}" has no model.`);
  }
  if (!Object.hasOwn(LOCATION_LABELS, source.declaredLocation)) {
    throw new DisclosureInputError(`${label} "${source.name}" has no valid declared location.`);
  }
  return {
    role,
    name: source.name,
    ...(source.origin === undefined ? {} : { origin: source.origin }),
    ...(source.model === undefined ? {} : { model: source.model }),
    declaredLocation: source.declaredLocation,
    receives: normalizeCategories([...MINIMUM_RECEIVES[role], ...(source.receives ?? [])]),
  };
}

/** True only when every recipient declares `this_device`. */
export function allOnDevice(recipients: readonly Recipient[]): boolean {
  return recipients.every((recipient) => recipient.declaredLocation === 'this_device');
}

/** Every data category any recipient receives, deduplicated and sorted. */
export function dataCategories(recipients: readonly Recipient[]): DataCategory[] {
  return normalizeCategories(recipients.flatMap((recipient) => recipient.receives));
}

/** Deduplicated and sorted. Unknown values are kept, so they still change the fingerprint. */
function normalizeCategories(categories: readonly DataCategory[]): DataCategory[] {
  return [...new Set(categories)].sort();
}

// =================================================================================================
// Fingerprint
// =================================================================================================

/** A fingerprint is 64 lowercase hex characters. */
const FINGERPRINT = /^[0-9a-f]{64}$/;

export const isFingerprint = (value: unknown): value is string =>
  typeof value === 'string' && FINGERPRINT.test(value);

/**
 * SHA-256, as lowercase hex, of `canonicalConsentJson(recipients, categories)`.
 *
 * The value ignores the order of recipients and categories and exact duplicates. It changes when a
 * recipient's role, name, origin, model, declared location, or received categories change, when a
 * recipient is added or removed, or when the data categories change.
 */
export async function fingerprint(
  recipients: readonly Recipient[],
  categories: readonly DataCategory[],
): Promise<string> {
  return sha256Hex(canonicalConsentJson(recipients, categories));
}

/**
 * Canonical JSON of the consent-relevant facts: each distinct recipient as
 * `{"role","name","origin","model","location","receives"}` (absent origin and model as `null`,
 * `receives` sorted and deduplicated), the recipients sorted by that JSON text, then the sorted,
 * deduplicated `categories`. Key order is fixed. `JSON.stringify` escapes lone surrogates, so
 * distinct strings stay distinct after UTF-8 encoding.
 *
 * `role` is included beyond the design's field list. A service that moves to another role is a
 * change the viewer did not accept, so it asks for consent again.
 */
export function canonicalConsentJson(recipients: readonly Recipient[], categories: readonly DataCategory[]): string {
  const entries = [...new Set(recipients.map(recipientKey))].sort();
  return `{"recipients":[${entries.join(',')}],"categories":${JSON.stringify(normalizeCategories(categories))}}`;
}

function recipientKey(recipient: Recipient): string {
  return JSON.stringify({
    role: recipient.role,
    name: recipient.name,
    origin: recipient.origin ?? null,
    model: recipient.model ?? null,
    location: recipient.declaredLocation,
    receives: normalizeCategories(recipient.receives),
  });
}

/** SHA-256 of the UTF-8 bytes of `text`, as lowercase hex, through Web Crypto. */
export async function sha256Hex(text: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

// =================================================================================================
// Egress decision
// =================================================================================================

/** Which runtime messages carry caption data. Typed against `CaptionBearingKind` in `types.ts`. */
const CAPTION_BEARING: { readonly [K in WorkerRequestKind]: K extends CaptionBearingKind ? true : false } = {
  /** Reads a bundled caption file. Nothing leaves the extension. */
  loadCaptions: false,
  /** `GET /v0/info`. No caption data. */
  getDisclosure: false,
  createSession: true,
  gloss: true,
  render: true,
  abort: false,
  abortAll: false,
  /** `DELETE /v0/sessions/{id}`. No caption data. */
  closeSession: false,
};

/** Whether each renderer kind counts as a configured (non-null) renderer. */
const RENDERER_CONFIGURED: { readonly [K in RendererKind]: K extends 'none' ? false : true } = {
  none: false,
  lexicon_pose: true,
  lexicon_clips: true,
  avatar: true,
  synthesis: true,
  external: true,
  placeholder: true,
};

/** True for caption-bearing kinds. A kind this table does not know counts as caption-bearing. */
export function isCaptionBearing(kind: WorkerRequestKind): boolean {
  return Object.hasOwn(CAPTION_BEARING, kind) ? CAPTION_BEARING[kind] : true;
}

/**
 * Whether the worker may send a message of `kind` off the extension.
 *
 * Kinds that carry no caption data are always allowed. Caption-bearing kinds (`createSession`,
 * `gloss`, `render`, and any kind not known here) are allowed only when all of these hold:
 * - the stored decision is `accepted`;
 * - the stored fingerprint is a valid fingerprint equal to `currentFingerprint`;
 * - a renderer is configured (`rendererKind` is a known kind other than `none`).
 *
 * `currentFingerprint` is null while no disclosure has been built for the current configuration.
 */
export function mayEgress(
  kind: WorkerRequestKind,
  consentRecord: ConsentRecord | null | undefined,
  currentFingerprint: string | null,
  rendererKind: RendererKind,
): boolean {
  if (!isCaptionBearing(kind)) return true;
  if (!Object.hasOwn(RENDERER_CONFIGURED, rendererKind) || !RENDERER_CONFIGURED[rendererKind]) return false;
  if (consentRecord == null || consentRecord.decision !== 'accepted') return false;
  return isFingerprint(currentFingerprint) && consentRecord.fingerprint === currentFingerprint;
}

// =================================================================================================
// Disclosure text
// =================================================================================================

/** Fixed disclosure strings. `noDataOffDevice` is the exact text of Requirement 10.8. */
export const DISCLOSURE_TEXT = {
  title: 'Caption sending',
  noDataOffDevice: 'No data is sent off your device',
  captionTextOffDevice: 'Caption text from the current video will be sent off your device.',
  captionTextAndGlossOffDevice:
    'Caption text from the current video, and gloss derived from it, will be sent off your device.',
  glossOffDevice: 'Gloss derived from the caption text of the current video will be sent off your device.',
  recipientsIntro: 'These services receive caption text from the current video or gloss derived from it:',
  locationNote: "Locations are declarations by the operator's configuration. The extension does not verify them.",
} as const;

const ROLE_LABELS: { readonly [R in RecipientRole]: string } = {
  generation_service: 'Generation service',
  model_provider: 'Model provider',
  signing_renderer: 'Signing renderer',
};

const LOCATION_LABELS: { readonly [L in DeclaredLocation]: string } = {
  this_device: 'this device',
  remote: 'off this device',
};

const CATEGORY_LABELS: { readonly [C in DataCategory]: string } = {
  caption_text: 'caption text',
  gloss_from_captions: 'gloss derived from caption text',
};

/** Plain-text disclosure content. The UI inserts it as text, never as HTML. */
export interface DisclosureContent {
  title: string;
  /** "No data is sent off your device" exactly when every recipient declares `this_device`; otherwise what leaves the device. */
  summary: string;
  recipientsIntro: string;
  /** One line per recipient, in disclosure order: role, name, model, origin, declared location, and categories. */
  recipients: string[];
  /** Always present: locations are declarations by the operator's configuration. */
  locationNote: string;
}

/**
 * The text of a disclosure. "No data is sent off your device" is used only when the disclosure's
 * `allOnDevice` flag is set and every listed recipient declares `this_device`.
 */
export function disclosureContent(disclosure: Disclosure): DisclosureContent {
  return {
    title: DISCLOSURE_TEXT.title,
    summary: summaryText(disclosure),
    recipientsIntro: DISCLOSURE_TEXT.recipientsIntro,
    recipients: disclosure.recipients.map(recipientLine),
    locationNote: DISCLOSURE_TEXT.locationNote,
  };
}

function summaryText(disclosure: Disclosure): string {
  if (disclosure.allOnDevice && allOnDevice(disclosure.recipients)) return DISCLOSURE_TEXT.noDataOffDevice;
  const offDevice = new Set(
    disclosure.recipients
      .filter((recipient) => recipient.declaredLocation !== 'this_device')
      .flatMap((recipient) => recipient.receives),
  );
  const gloss = offDevice.has('gloss_from_captions');
  // Caption text is stated unless only gloss is known to leave the device (Requirement 10.3).
  if (gloss && !offDevice.has('caption_text')) return DISCLOSURE_TEXT.glossOffDevice;
  return gloss ? DISCLOSURE_TEXT.captionTextAndGlossOffDevice : DISCLOSURE_TEXT.captionTextOffDevice;
}

function recipientLine(recipient: Recipient): string {
  const identity = [`${ROLE_LABELS[recipient.role]}: ${recipient.name}`];
  if (recipient.model !== undefined) identity.push(`model ${recipient.model}`);
  if (recipient.origin !== undefined) identity.push(`at ${recipient.origin}`);
  const receives =
    recipient.receives.length === 0 ? 'nothing' : recipient.receives.map((category) => CATEGORY_LABELS[category]).join(', ');
  return (
    `${identity.join(', ')}. ` +
    `Declared location: ${LOCATION_LABELS[recipient.declaredLocation]}. ` +
    `Receives: ${receives}.`
  );
}
