/**
 * Unit checks for the disclosure, fingerprint, and egress decision (task 9.1). Task 9.2 adds the
 * property test for Property 24. Every service, provider, model, renderer, and origin here is fake;
 * `.invalid` hosts cannot resolve, and nothing is contacted.
 */
import { describe, expect, it } from 'vitest';
import {
  allOnDevice,
  buildDisclosure,
  canonicalConsentJson,
  dataCategories,
  DISCLOSURE_TEXT,
  disclosureContent,
  DisclosureInputError,
  type DisclosureServiceInfo,
  fingerprint,
  isCaptionBearing,
  isFingerprint,
  mayEgress,
  sha256Hex,
} from './consent';
import type { ConsentRecord, Disclosure, Recipient, RendererKind, WorkerRequestKind } from './types';

const SERVICE_INFO: DisclosureServiceInfo = {
  service: { name: 'Fake Generation Service', origin: 'http://127.0.0.1:1', declaredLocation: 'this_device' },
  modelProviders: [
    { name: 'Fake Provider A', model: 'fake-model-a', origin: 'https://provider-a.invalid', declaredLocation: 'remote' },
    { name: 'Fake Provider B', model: 'fake-model-b', declaredLocation: 'remote', receives: ['gloss_from_captions'] },
  ],
};

const RENDERER: Recipient = {
  role: 'signing_renderer',
  name: 'Fake Renderer',
  origin: 'https://renderer.invalid',
  declaredLocation: 'remote',
  receives: ['gloss_from_captions'],
};

const LOCAL_INFO: DisclosureServiceInfo = {
  service: { name: 'Fake Local Service', declaredLocation: 'this_device' },
  modelProviders: [{ name: 'Fake Local Runtime', model: 'fake-local-model', declaredLocation: 'this_device' }],
};
const LOCAL_RENDERER: Recipient = { ...RENDERER, name: 'Fake Local Renderer', declaredLocation: 'this_device' };

const service: Recipient = {
  role: 'generation_service',
  name: 'Fake Generation Service',
  declaredLocation: 'this_device',
  receives: ['caption_text'],
};
const provider: Recipient = {
  role: 'model_provider',
  name: 'Fake Provider A',
  model: 'fake-model-a',
  origin: 'https://provider-a.invalid',
  declaredLocation: 'remote',
  receives: ['caption_text'],
};
const BASE = [service, provider, RENDERER];
const BASE_CATEGORIES = dataCategories(BASE);

describe('sha256Hex', () => {
  it('matches the FIPS 180-2 test vectors', async () => {
    expect(await sha256Hex('abc')).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
    expect(await sha256Hex('')).toBe('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
  });
});

describe('fingerprint', () => {
  it('is the SHA-256 of the canonical JSON, with a fixed key order and nulls for absent fields', async () => {
    const json = canonicalConsentJson([service], ['caption_text']);
    expect(json).toBe(
      '{"recipients":[{"role":"generation_service","name":"Fake Generation Service","origin":null,"model":null,' +
        '"location":"this_device","receives":["caption_text"]}],"categories":["caption_text"]}',
    );
    const value = await fingerprint([service], ['caption_text']);
    expect(value).toBe(await sha256Hex(json));
    expect(isFingerprint(value)).toBe(true);
  });

  it('ignores recipient order, exact duplicates, and category order and duplicates', async () => {
    const base = await fingerprint(BASE, BASE_CATEGORIES);
    expect(await fingerprint([RENDERER, provider, service, provider], BASE_CATEGORIES)).toBe(base);
    expect(
      await fingerprint(
        [{ ...provider, receives: ['caption_text', 'caption_text'] }, service, RENDERER],
        ['gloss_from_captions', 'caption_text', 'gloss_from_captions'],
      ),
    ).toBe(base);
  });

  it.each<[string, Recipient[], Recipient['receives']]>([
    ['a name', [service, { ...provider, name: 'Fake Provider C' }, RENDERER], BASE_CATEGORIES],
    ['an origin', [service, { ...provider, origin: 'https://provider-c.invalid' }, RENDERER], BASE_CATEGORIES],
    ['an origin removed', [service, { ...RENDERER, origin: undefined }, provider].map(stripUndefined), BASE_CATEGORIES],
    ['a model', [service, { ...provider, model: 'fake-model-c' }, RENDERER], BASE_CATEGORIES],
    ['a location', [{ ...service, declaredLocation: 'remote' }, provider, RENDERER], BASE_CATEGORIES],
    ['received categories', [service, { ...provider, receives: ['caption_text', 'gloss_from_captions'] }, RENDERER], BASE_CATEGORIES],
    ['the data categories', BASE, ['caption_text']],
    ['a role', [service, provider, { ...RENDERER, role: 'model_provider' }], BASE_CATEGORIES],
    ['an added recipient', [...BASE, { ...provider, name: 'Fake Provider D' }], BASE_CATEGORIES],
    ['a removed recipient', [service, RENDERER], BASE_CATEGORIES],
  ])('changes with %s', async (_label, recipients, categories) => {
    expect(await fingerprint(recipients, categories)).not.toBe(await fingerprint(BASE, BASE_CATEGORIES));
  });
});

describe('buildDisclosure', () => {
  it('lists the service, each provider in order, then the renderer, with location and categories', async () => {
    const disclosure = await buildDisclosure(SERVICE_INFO, RENDERER);
    expect(disclosure.recipients).toStrictEqual([
      {
        role: 'generation_service',
        name: 'Fake Generation Service',
        origin: 'http://127.0.0.1:1',
        declaredLocation: 'this_device',
        receives: ['caption_text'],
      },
      {
        role: 'model_provider',
        name: 'Fake Provider A',
        origin: 'https://provider-a.invalid',
        model: 'fake-model-a',
        declaredLocation: 'remote',
        receives: ['caption_text'],
      },
      {
        role: 'model_provider',
        name: 'Fake Provider B',
        model: 'fake-model-b',
        declaredLocation: 'remote',
        // Declared categories are added to the role minimum.
        receives: ['caption_text', 'gloss_from_captions'],
      },
      {
        role: 'signing_renderer',
        name: 'Fake Renderer',
        origin: 'https://renderer.invalid',
        declaredLocation: 'remote',
        receives: ['gloss_from_captions'],
      },
    ]);
    expect(disclosure.allOnDevice).toBe(false);
    expect(disclosure.fingerprint).toBe(await fingerprint(disclosure.recipients, ['caption_text', 'gloss_from_captions']));
    // The disclosure survives the runtime-message JSON round trip.
    expect(JSON.parse(JSON.stringify(disclosure))).toStrictEqual(disclosure);
  });

  it('lists no renderer for null, lists the renderer as the Signing_Renderer, and lists duplicates once', async () => {
    const withoutRenderer = await buildDisclosure(SERVICE_INFO, null);
    expect(withoutRenderer.recipients.map((r) => r.role)).toStrictEqual(['generation_service', 'model_provider', 'model_provider']);

    const misrolled = await buildDisclosure(SERVICE_INFO, { ...RENDERER, role: 'model_provider', receives: [] });
    expect(misrolled.recipients.at(-1)).toMatchObject({ role: 'signing_renderer', receives: ['gloss_from_captions'] });

    const twice = await buildDisclosure({ ...LOCAL_INFO, modelProviders: [...LOCAL_INFO.modelProviders, ...LOCAL_INFO.modelProviders] }, null);
    expect(twice.recipients).toHaveLength(2);
  });

  it('sets allOnDevice only when every recipient declares this_device', async () => {
    expect((await buildDisclosure(LOCAL_INFO, LOCAL_RENDERER)).allOnDevice).toBe(true);
    expect((await buildDisclosure(LOCAL_INFO, RENDERER)).allOnDevice).toBe(false);
    expect(allOnDevice([service, provider])).toBe(false);
    expect(allOnDevice([service])).toBe(true);
  });

  it('asks for consent again when the configured model changes', async () => {
    const before = await buildDisclosure(LOCAL_INFO, LOCAL_RENDERER);
    const after = await buildDisclosure(
      { ...LOCAL_INFO, modelProviders: [{ name: 'Fake Local Runtime', model: 'fake-local-model-2', declaredLocation: 'this_device' }] },
      LOCAL_RENDERER,
    );
    expect(after.fingerprint).not.toBe(before.fingerprint);
    expect(mayEgress('gloss', { decision: 'accepted', fingerprint: before.fingerprint }, after.fingerprint, 'placeholder')).toBe(false);
  });

  it.each<[string, DisclosureServiceInfo, Recipient | null]>([
    ['an empty service name', { ...LOCAL_INFO, service: { name: ' ', declaredLocation: 'this_device' } }, null],
    ['an empty provider model', { ...LOCAL_INFO, modelProviders: [{ name: 'Fake P', model: '', declaredLocation: 'remote' }] }, null],
    ['an empty renderer name', LOCAL_INFO, { ...RENDERER, name: '' }],
    [
      'an unknown location',
      { ...LOCAL_INFO, service: { name: 'Fake S', declaredLocation: 'nearby' as unknown as 'remote' } },
      null,
    ],
  ])('rejects %s', async (_label, info, renderer) => {
    await expect(buildDisclosure(info, renderer)).rejects.toBeInstanceOf(DisclosureInputError);
  });
});

describe('disclosureContent', () => {
  it('names every recipient with its location and categories, and states that locations are declarations', async () => {
    const content = disclosureContent(await buildDisclosure(SERVICE_INFO, RENDERER));
    expect(content.summary).toBe(DISCLOSURE_TEXT.captionTextAndGlossOffDevice);
    expect(content.recipients).toStrictEqual([
      'Generation service: Fake Generation Service, at http://127.0.0.1:1. Declared location: this device. Receives: caption text.',
      'Model provider: Fake Provider A, model fake-model-a, at https://provider-a.invalid. Declared location: off this device. Receives: caption text.',
      'Model provider: Fake Provider B, model fake-model-b. Declared location: off this device. Receives: caption text, gloss derived from caption text.',
      'Signing renderer: Fake Renderer, at https://renderer.invalid. Declared location: off this device. Receives: gloss derived from caption text.',
    ]);
    expect(content.locationNote).toBe("Locations are declarations by the operator's configuration. The extension does not verify them.");
    expect(JSON.stringify(content)).not.toContain(DISCLOSURE_TEXT.noDataOffDevice);
  });

  it('says "No data is sent off your device" only when every recipient declares this_device', async () => {
    const local = disclosureContent(await buildDisclosure(LOCAL_INFO, LOCAL_RENDERER));
    expect(local.summary).toBe('No data is sent off your device');
    expect(local.locationNote).toBe(DISCLOSURE_TEXT.locationNote);

    // A flag that disagrees with the recipients does not produce the claim.
    const inconsistent: Disclosure = { ...(await buildDisclosure(LOCAL_INFO, RENDERER)), allOnDevice: true };
    expect(disclosureContent(inconsistent).summary).toBe(DISCLOSURE_TEXT.glossOffDevice);
  });

  it('states that caption text leaves the device when a caption recipient is remote', async () => {
    const info: DisclosureServiceInfo = { ...LOCAL_INFO, modelProviders: [{ ...SERVICE_INFO.modelProviders[0]! }] };
    expect(disclosureContent(await buildDisclosure(info, LOCAL_RENDERER)).summary).toBe(DISCLOSURE_TEXT.captionTextOffDevice);
  });
});

describe('mayEgress', () => {
  const FP = 'a'.repeat(64);
  const OTHER_FP = 'b'.repeat(64);
  const accepted: ConsentRecord = { decision: 'accepted', fingerprint: FP };
  const captionBearing: WorkerRequestKind[] = ['createSession', 'gloss', 'render'];
  const other: WorkerRequestKind[] = ['loadCaptions', 'getDisclosure', 'abort', 'abortAll', 'closeSession'];

  it('classifies the caption-bearing kinds, and treats an unknown kind as caption-bearing', () => {
    for (const kind of captionBearing) expect(isCaptionBearing(kind)).toBe(true);
    for (const kind of other) expect(isCaptionBearing(kind)).toBe(false);
    expect(isCaptionBearing('uploadEverything' as WorkerRequestKind)).toBe(true);
    expect(mayEgress('uploadEverything' as WorkerRequestKind, undefined, null, 'none')).toBe(false);
  });

  it('allows kinds without caption data in every state', () => {
    for (const kind of other) expect(mayEgress(kind, undefined, null, 'none')).toBe(true);
  });

  it('allows caption-bearing kinds when accepted for the current fingerprint with a configured renderer', () => {
    for (const kind of captionBearing) expect(mayEgress(kind, accepted, FP, 'lexicon_pose')).toBe(true);
  });

  it.each<[string, ConsentRecord | null | undefined, string | null, RendererKind]>([
    ['no consent record', undefined, FP, 'lexicon_pose'],
    ['a null consent record', null, FP, 'lexicon_pose'],
    ['a declined or withdrawn decision', { decision: 'declined', fingerprint: FP }, FP, 'lexicon_pose'],
    ['a different current fingerprint', accepted, OTHER_FP, 'lexicon_pose'],
    ['no current fingerprint', accepted, null, 'lexicon_pose'],
    ['an invalid fingerprint, even when equal', { decision: 'accepted', fingerprint: '' }, '', 'lexicon_pose'],
    ['the null renderer', accepted, FP, 'none'],
    ['an unknown renderer kind', accepted, FP, 'mystery' as RendererKind],
  ])('rejects caption-bearing kinds with %s', (_label, consent, current, renderer) => {
    for (const kind of captionBearing) expect(mayEgress(kind, consent, current, renderer)).toBe(false);
  });
});

/** Drops keys whose value is `undefined`, as a JSON round trip would. */
function stripUndefined(recipient: Recipient): Recipient {
  return JSON.parse(JSON.stringify(recipient)) as Recipient;
}
