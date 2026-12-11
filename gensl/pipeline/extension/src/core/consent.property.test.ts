/**
 * Property test for the disclosure and its fingerprint (task 9.2, Property 24).
 *
 * Each run builds the disclosure for two recipient configurations: a generated configuration and a
 * copy changed by a random list of edits. For each disclosure the property checks:
 * - Every configured recipient is listed once, with its role, name, origin, model, declared
 *   location, and data categories, and nothing else is listed. Each role has a minimum category
 *   (`caption_text` for the Generation_Service and each Model_Provider, `gloss_from_captions` for
 *   the Signing_Renderer), so every recipient has a non-empty `receives` set and is listed. The
 *   renderer is listed as the Signing_Renderer whatever role it reports. Exact duplicates are
 *   listed once. The disclosure text names each recipient with its role, location, and categories,
 *   and always states that locations are declarations by the operator's configuration.
 * - "No data is sent off your device" appears exactly when every recipient declares `this_device`.
 *
 * For the pair it checks that the fingerprints are equal exactly when the consent facts are equal.
 * The consent facts are the set of distinct recipients, each with the fields the design lists
 * (name, origin, model, location) plus its data categories, so an added, removed, or replaced
 * recipient and any change in the categories sent also count as changes (Requirement 10.10).
 *
 * Deviation from the design: `consent.ts` also puts each recipient's `role` in the fingerprint
 * (task 9.1). The facts here therefore include `role`, and a share of the runs moves the renderer to
 * a Model_Provider with the same name, origin, model, location, and categories, so only the role
 * differs. The design's field list alone would expect the same fingerprint for those runs.
 *
 * Edits that do not change the facts (reordering or repeating providers, reordering or repeating
 * declared categories, declaring a role's minimum category, changing the role the renderer reports)
 * are mixed with edits that usually do. The expected outcome always comes from comparing the facts,
 * never from the edit kind, so edits that cancel out or turn out to repeat an existing recipient are
 * judged correctly.
 *
 * Every service, provider, model, renderer, and origin here is fake. Origins use the `.invalid`
 * top-level domain, which cannot resolve, and nothing is contacted.
 *
 * **Validates: Requirements 10.4, 10.8, 10.10**
 */
import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import {
  buildDisclosure,
  type DeclaredModelProvider,
  type DeclaredService,
  DISCLOSURE_TEXT,
  disclosureContent,
  type DisclosureServiceInfo,
  isFingerprint,
} from './consent';
import type { DataCategory, Disclosure, Recipient } from './types';

type Role = Recipient['role'];
type Location = Recipient['declaredLocation'];

/** The exact text of Requirement 10.8. */
const NO_DATA_OFF_DEVICE = 'No data is sent off your device';

/** Disclosure text the viewer reads, pinned here so a label change is visible in this test. */
const ROLE_TEXT: Record<Role, string> = {
  generation_service: 'Generation service',
  model_provider: 'Model provider',
  signing_renderer: 'Signing renderer',
};
const LOCATION_TEXT: Record<Location, string> = { this_device: 'this device', remote: 'off this device' };
const CATEGORY_TEXT: Record<DataCategory, string> = {
  caption_text: 'caption text',
  gloss_from_captions: 'gloss derived from caption text',
};

/**
 * What each role receives whatever it declares. The extension uploads caption text to the
 * Generation_Service, the service passes it to each Model_Provider, and render requests carry gloss
 * derived from caption text.
 */
const ROLE_MINIMUM: Record<Role, readonly DataCategory[]> = {
  generation_service: ['caption_text'],
  model_provider: ['caption_text'],
  signing_renderer: ['gloss_from_captions'],
};

/** Used when a renderer without a model moves to a Model_Provider, which needs one. */
const FALLBACK_MODEL = 'fake-model-fallback';

interface Config {
  info: DisclosureServiceInfo;
  renderer: Recipient | null;
}

/** The fields every configured recipient source shares. */
interface SourceFields {
  name: string;
  origin?: string;
  model?: string;
  declaredLocation: Location;
  receives?: readonly DataCategory[];
}

// =================================================================================================
// Generators
// =================================================================================================

/** Name pieces: letters, JSON syntax, composed and decomposed accents, lone surrogates, and NUL. */
const namePieceArb = fc.constantFrom(
  'A', 'b', ' ', '"', '\\', ',', ':', '{', '}', '\u00e9', 'e\u0301', '\uD800', '\uDC00', '\uFFFD', '\u0000',
);
/** Clearly fake names, never blank. A small fixed pool makes collisions across recipients common. */
const nameArb = fc.oneof(
  fc.constantFrom('Fake Service A', 'Fake Provider A', 'Fake Provider B', 'Fake Renderer A'),
  fc.string({ unit: namePieceArb, maxLength: 3 }).map((rest) => `Fake ${rest}`),
);
const originArb = fc.constantFrom(
  'https://service-a.invalid',
  'https://provider-a.invalid',
  'https://provider-b.invalid',
  'https://renderer-a.invalid',
  'http://fake-local.invalid:8787',
);
const modelArb = fc.constantFrom('fake-model-a', 'fake-model-b', 'fake-model-c');
const categoryArb = fc.constantFrom<DataCategory>('caption_text', 'gloss_from_captions');
/** Declared categories, possibly empty, repeated, or out of order. */
const receivesArb = fc.array(categoryArb, { maxLength: 3 });
const roleArb = fc.constantFrom<Role>('generation_service', 'model_provider', 'signing_renderer');
const anyLocationArb = fc.constantFrom<Location>('this_device', 'remote');

function serviceArb(location: fc.Arbitrary<Location>): fc.Arbitrary<DeclaredService> {
  return fc.record(
    { name: nameArb, declaredLocation: location, origin: originArb, receives: receivesArb },
    { requiredKeys: ['name', 'declaredLocation'] },
  );
}

function providerArb(location: fc.Arbitrary<Location>): fc.Arbitrary<DeclaredModelProvider> {
  return fc.record(
    { name: nameArb, model: modelArb, declaredLocation: location, origin: originArb, receives: receivesArb },
    { requiredKeys: ['name', 'model', 'declaredLocation'] },
  );
}

/** A renderer description. Its `role` is any role, because `buildDisclosure` must ignore it. */
function rendererArb(location: fc.Arbitrary<Location>): fc.Arbitrary<Recipient> {
  return fc.record(
    { role: roleArb, name: nameArb, origin: originArb, model: modelArb, declaredLocation: location, receives: receivesArb },
    { requiredKeys: ['role', 'name', 'declaredLocation', 'receives'] },
  );
}

/**
 * A renderer whose move to a Model_Provider changes only the role: it has a model, and it declares
 * `caption_text`, the Model_Provider minimum.
 */
const roleOnlyRendererArb: fc.Arbitrary<Recipient> = fc.record({
  role: roleArb,
  name: nameArb,
  origin: originArb,
  model: modelArb,
  declaredLocation: anyLocationArb,
  receives: receivesArb.map((receives): DataCategory[] => [...receives, 'caption_text']),
});

/**
 * A configuration whose recipients all take their location from `location`. Providers are picked
 * with repeats from a small pool, so exact duplicates are common.
 */
function configArb(location: fc.Arbitrary<Location>): fc.Arbitrary<Config> {
  return fc
    .record({
      service: serviceArb(location),
      providerPool: fc.array(providerArb(location), { minLength: 1, maxLength: 3 }),
      picks: fc.array(fc.nat(), { maxLength: 4 }),
      renderer: fc.option(rendererArb(location), { nil: null }),
    })
    .map(({ service, providerPool, picks, renderer }) => ({
      info: { service, modelProviders: picks.map((pick) => providerPool[pick % providerPool.length]!) },
      renderer,
    }));
}

/** About half the configurations declare every recipient on this device. */
const someConfigArb = fc.oneof(configArb(fc.constant<Location>('this_device')), configArb(anyLocationArb));

// =================================================================================================
// Edits
// =================================================================================================

type Target = { kind: 'service' } | { kind: 'provider'; index: number } | { kind: 'renderer' };

type SourceEdit =
  // These leave the consent facts as they are.
  | { op: 'reorderReceives' }
  | { op: 'declareMinimum' }
  // These usually change them.
  | { op: 'rename'; name: string }
  | { op: 'setOrigin'; origin: string | null }
  | { op: 'setModel'; model: string | null }
  | { op: 'flipLocation' }
  | { op: 'declareCategory'; category: DataCategory }
  | { op: 'clearReceives' };

type ConfigEdit =
  | { op: 'source'; target: Target; edit: SourceEdit }
  // These leave the consent facts as they are.
  | { op: 'reverseProviders' }
  | { op: 'rotateProviders'; by: number }
  | { op: 'duplicateProvider'; index: number; at: number }
  | { op: 'rendererRole'; role: Role }
  // These usually change them.
  | { op: 'addProvider'; provider: DeclaredModelProvider; at: number }
  | { op: 'removeProvider'; index: number }
  | { op: 'replaceProvider'; index: number; provider: DeclaredModelProvider }
  | { op: 'replaceRenderer'; renderer: Recipient | null }
  | { op: 'rendererToProvider'; at: number }
  | { op: 'providerToRenderer'; index: number };

const targetArb: fc.Arbitrary<Target> = fc.oneof(
  fc.constant<Target>({ kind: 'service' }),
  fc.nat().map((index): Target => ({ kind: 'provider', index })),
  fc.constant<Target>({ kind: 'renderer' }),
);

const keepingEditArb: fc.Arbitrary<ConfigEdit> = fc.oneof(
  fc
    .tuple(targetArb, fc.constantFrom<SourceEdit>({ op: 'reorderReceives' }, { op: 'declareMinimum' }))
    .map(([target, edit]): ConfigEdit => ({ op: 'source', target, edit })),
  fc.constant<ConfigEdit>({ op: 'reverseProviders' }),
  fc.nat().map((by): ConfigEdit => ({ op: 'rotateProviders', by })),
  fc.tuple(fc.nat(), fc.nat()).map(([index, at]): ConfigEdit => ({ op: 'duplicateProvider', index, at })),
  roleArb.map((role): ConfigEdit => ({ op: 'rendererRole', role })),
);

const sourceChangeArb: fc.Arbitrary<SourceEdit> = fc.oneof(
  nameArb.map((name): SourceEdit => ({ op: 'rename', name })),
  fc.option(originArb, { nil: null }).map((origin): SourceEdit => ({ op: 'setOrigin', origin })),
  fc.option(modelArb, { nil: null }).map((model): SourceEdit => ({ op: 'setModel', model })),
  fc.constant<SourceEdit>({ op: 'flipLocation' }),
  categoryArb.map((category): SourceEdit => ({ op: 'declareCategory', category })),
  fc.constant<SourceEdit>({ op: 'clearReceives' }),
);

const changingEditArb: fc.Arbitrary<ConfigEdit> = fc.oneof(
  {
    weight: 4,
    arbitrary: fc.tuple(targetArb, sourceChangeArb).map(([target, edit]): ConfigEdit => ({ op: 'source', target, edit })),
  },
  {
    weight: 1,
    arbitrary: fc
      .tuple(providerArb(anyLocationArb), fc.nat())
      .map(([provider, at]): ConfigEdit => ({ op: 'addProvider', provider, at })),
  },
  { weight: 1, arbitrary: fc.nat().map((index): ConfigEdit => ({ op: 'removeProvider', index })) },
  {
    weight: 1,
    arbitrary: fc
      .tuple(fc.nat(), providerArb(anyLocationArb))
      .map(([index, provider]): ConfigEdit => ({ op: 'replaceProvider', index, provider })),
  },
  {
    weight: 1,
    arbitrary: fc
      .option(rendererArb(anyLocationArb), { nil: null })
      .map((renderer): ConfigEdit => ({ op: 'replaceRenderer', renderer })),
  },
  { weight: 1, arbitrary: fc.nat().map((at): ConfigEdit => ({ op: 'rendererToProvider', at })) },
  { weight: 1, arbitrary: fc.nat().map((index): ConfigEdit => ({ op: 'providerToRenderer', index })) },
);

function applyEdits(config: Config, edits: readonly ConfigEdit[]): Config {
  return edits.reduce(applyEdit, config);
}

/** Returns a changed copy. Generated values are never mutated, because fast-check reuses them. */
function applyEdit(config: Config, edit: ConfigEdit): Config {
  const providers = config.info.modelProviders;
  const withProviders = (modelProviders: readonly DeclaredModelProvider[]): Config => ({
    ...config,
    info: { ...config.info, modelProviders },
  });
  switch (edit.op) {
    case 'source':
      return editSource(config, edit.target, edit.edit);
    case 'reverseProviders':
      return withProviders([...providers].reverse());
    case 'rotateProviders': {
      if (providers.length === 0) return config;
      const by = edit.by % providers.length;
      return withProviders([...providers.slice(by), ...providers.slice(0, by)]);
    }
    case 'duplicateProvider':
      if (providers.length === 0) return config;
      return withProviders(insertAt(providers, edit.at, providers[edit.index % providers.length]!));
    case 'rendererRole':
      return config.renderer === null ? config : { ...config, renderer: { ...config.renderer, role: edit.role } };
    case 'addProvider':
      return withProviders(insertAt(providers, edit.at, edit.provider));
    case 'removeProvider':
      if (providers.length === 0) return config;
      return withProviders(providers.toSpliced(edit.index % providers.length, 1));
    case 'replaceProvider':
      if (providers.length === 0) return config;
      return withProviders(providers.with(edit.index % providers.length, edit.provider));
    case 'replaceRenderer':
      return { ...config, renderer: edit.renderer };
    case 'rendererToProvider': {
      const renderer = config.renderer;
      if (renderer === null) return config;
      // The Model_Provider minimum is caption_text. Declaring gloss as well keeps the renderer's
      // categories when the renderer declared caption_text.
      const provider: DeclaredModelProvider = {
        name: renderer.name,
        model: renderer.model ?? FALLBACK_MODEL,
        declaredLocation: renderer.declaredLocation,
        ...(renderer.origin === undefined ? {} : { origin: renderer.origin }),
        receives: [...renderer.receives, 'gloss_from_captions'],
      };
      return { info: { ...config.info, modelProviders: insertAt(providers, edit.at, provider) }, renderer: null };
    }
    case 'providerToRenderer': {
      if (providers.length === 0) return config;
      const index = edit.index % providers.length;
      const provider = providers[index]!;
      const renderer: Recipient = {
        role: 'signing_renderer',
        name: provider.name,
        model: provider.model,
        declaredLocation: provider.declaredLocation,
        ...(provider.origin === undefined ? {} : { origin: provider.origin }),
        receives: [...(provider.receives ?? []), 'caption_text'],
      };
      return { info: { ...config.info, modelProviders: providers.toSpliced(index, 1) }, renderer };
    }
  }
}

function editSource(config: Config, target: Target, edit: SourceEdit): Config {
  switch (target.kind) {
    case 'service': {
      const service = applySourceEdit(config.info.service, 'generation_service', edit);
      return { ...config, info: { ...config.info, service } };
    }
    case 'provider': {
      const providers = config.info.modelProviders;
      if (providers.length === 0) return config;
      const index = target.index % providers.length;
      const before = providers[index]!;
      const after = applySourceEdit(before, 'model_provider', edit);
      // A Model_Provider always has a model, so removing it leaves the old one.
      const provider: DeclaredModelProvider = { ...after, model: after.model ?? before.model };
      return { ...config, info: { ...config.info, modelProviders: providers.with(index, provider) } };
    }
    case 'renderer': {
      const renderer = config.renderer;
      if (renderer === null) return config;
      const after = applySourceEdit(renderer, 'signing_renderer', edit);
      return { ...config, renderer: { ...after, role: renderer.role, receives: [...(after.receives ?? [])] } };
    }
  }
}

function applySourceEdit(source: SourceFields, role: Role, edit: SourceEdit): SourceFields {
  const receives = source.receives ?? [];
  switch (edit.op) {
    case 'reorderReceives': {
      const reversed = [...receives].reverse();
      return { ...source, receives: [...reversed, ...reversed] };
    }
    case 'declareMinimum':
      return { ...source, receives: [...ROLE_MINIMUM[role], ...receives] };
    case 'rename':
      return { ...source, name: edit.name };
    case 'setOrigin':
      return withOptional(source, 'origin', edit.origin);
    case 'setModel':
      // The Generation_Service declares no model.
      return role === 'generation_service' ? source : withOptional(source, 'model', edit.model);
    case 'flipLocation':
      return { ...source, declaredLocation: source.declaredLocation === 'remote' ? 'this_device' : 'remote' };
    case 'declareCategory':
      return { ...source, receives: [...receives, edit.category] };
    case 'clearReceives':
      return { ...source, receives: [] };
  }
}

/** Sets `key`, or removes it for null. A removed key is absent, not `undefined`. */
function withOptional(source: SourceFields, key: 'origin' | 'model', value: string | null): SourceFields {
  const copy = { ...source };
  if (value === null) delete copy[key];
  else copy[key] = value;
  return copy;
}

function insertAt<T>(list: readonly T[], at: number, item: T): T[] {
  return list.toSpliced(at % (list.length + 1), 0, item);
}

/** A configured renderer moved to a Model_Provider with the same name, origin, model, location, and categories. */
const roleOnlyPairArb = fc
  .record({
    config: configArb(anyLocationArb),
    renderer: roleOnlyRendererArb,
    keeping: fc.array(keepingEditArb, { maxLength: 3 }),
    at: fc.nat(),
  })
  .map(({ config, renderer, keeping, at }) => {
    const before: Config = { ...config, renderer };
    return { before, after: applyEdits(before, [...keeping, { op: 'rendererToProvider', at }]) };
  });

const editedPairArb = fc
  .record({
    before: someConfigArb,
    // Lists of only keeping edits, including the empty list, are common.
    edits: fc.array(fc.oneof(keepingEditArb, changingEditArb), { maxLength: 4 }),
  })
  .map(({ before, edits }) => ({ before, after: applyEdits(before, edits) }));

const pairArb = fc.oneof({ weight: 4, arbitrary: editedPairArb }, { weight: 1, arbitrary: roleOnlyPairArb });

// =================================================================================================
// Oracle
// =================================================================================================

function configuredSources(config: Config): { role: Role; source: SourceFields }[] {
  return [
    { role: 'generation_service', source: config.info.service },
    ...config.info.modelProviders.map((source) => ({ role: 'model_provider' as const, source })),
    // The renderer is the Signing_Renderer whatever role it reports.
    ...(config.renderer === null ? [] : [{ role: 'signing_renderer' as const, source: config.renderer }]),
  ];
}

/** A recipient as the disclosure must list it: its declared categories plus the role minimum, sorted. */
function expectedRecipient(role: Role, source: SourceFields): Recipient {
  return {
    role,
    name: source.name,
    ...(source.origin === undefined ? {} : { origin: source.origin }),
    ...(source.model === undefined ? {} : { model: source.model }),
    declaredLocation: source.declaredLocation,
    receives: [...new Set([...ROLE_MINIMUM[role], ...(source.receives ?? [])])].sort(),
  };
}

/** Every configured recipient, each distinct one once. */
function expectedRecipients(config: Config): Recipient[] {
  const listed = configuredSources(config).map(({ role, source }) => expectedRecipient(role, source));
  return listed.filter((recipient, index) => listed.findIndex((other) => sameRecipient(recipient, other)) === index);
}

/**
 * Whether two recipients carry the same consent facts. Strings compare with `===`, so the check
 * does not depend on any encoding. Categories are sorted and deduplicated by `expectedRecipient`.
 * `role` is included because `consent.ts` fingerprints it (see the deviation note above).
 */
function sameRecipient(a: Recipient, b: Recipient): boolean {
  return (
    a.role === b.role &&
    a.name === b.name &&
    a.origin === b.origin &&
    a.model === b.model &&
    a.declaredLocation === b.declaredLocation &&
    a.receives.length === b.receives.length &&
    a.receives.every((category, index) => category === b.receives[index])
  );
}

/**
 * Whether two recipient sets carry the same consent facts. The data categories of a disclosure are
 * the union of its recipients' categories, so equal recipient sets also mean equal categories.
 */
function sameConsentFacts(a: readonly Recipient[], b: readonly Recipient[]): boolean {
  return a.every((x) => b.some((y) => sameRecipient(x, y))) && b.every((y) => a.some((x) => sameRecipient(x, y)));
}

/** Requirements 10.4 and 10.8 for one configuration and its disclosure. */
function checkDisclosure(config: Config, disclosure: Disclosure): void {
  // Every configured recipient is listed exactly once, with all its fields, and nothing else is.
  const expected = expectedRecipients(config);
  expect(disclosure.recipients).toHaveLength(expected.length);
  for (const recipient of expected) {
    expect(disclosure.recipients.filter((listed) => sameRecipient(listed, recipient))).toStrictEqual([recipient]);
  }
  for (const listed of disclosure.recipients) expect(listed.receives.length).toBeGreaterThan(0);
  expect(isFingerprint(disclosure.fingerprint)).toBe(true);

  // The text names each recipient with its role, model, origin, declared location, and categories.
  const content = disclosureContent(disclosure);
  expect(content.recipients).toHaveLength(disclosure.recipients.length);
  disclosure.recipients.forEach((recipient, index) => {
    const line = content.recipients[index]!;
    expect(line.startsWith(`${ROLE_TEXT[recipient.role]}: ${recipient.name}`)).toBe(true);
    if (recipient.model !== undefined) expect(line).toContain(`model ${recipient.model}`);
    if (recipient.origin !== undefined) expect(line).toContain(`at ${recipient.origin}`);
    const ending =
      `Declared location: ${LOCATION_TEXT[recipient.declaredLocation]}. ` +
      `Receives: ${recipient.receives.map((category) => CATEGORY_TEXT[category]).join(', ')}.`;
    expect(line.slice(-ending.length)).toBe(ending);
  });
  expect(content.locationNote).toBe(DISCLOSURE_TEXT.locationNote);
  expect(content.locationNote).toContain("declarations by the operator's configuration");

  // "No data is sent off your device" appears exactly when every recipient declares this_device.
  const allLocal = configuredSources(config).every(({ source }) => source.declaredLocation === 'this_device');
  const text = [content.title, content.summary, content.recipientsIntro, ...content.recipients, content.locationNote];
  expect(disclosure.allOnDevice).toBe(allLocal);
  expect(content.summary === NO_DATA_OFF_DEVICE).toBe(allLocal);
  expect(text.some((part) => part.includes(NO_DATA_OFF_DEVICE))).toBe(allLocal);
}

// =================================================================================================
// Property
// =================================================================================================

describe('Property 24: The disclosure names every recipient', () => {
  // Feature: sign-lang-gen-youtube-overlay, Property 24: For any recipient configuration, the
  // disclosure lists every recipient with a non-empty receives set, with its name, declared
  // location, and data categories. "No data is sent off your device" appears exactly when every
  // listed recipient declares this_device. The fingerprint changes exactly when a recipient's name,
  // origin, model, or location changes, or the data categories change. (Implementation also
  // fingerprints role; see the deviation note above.)
  it('lists every recipient, claims no egress only when all are on this device, and fingerprints the consent facts', async () => {
    await fc.assert(
      fc.asyncProperty(pairArb, async ({ before, after }) => {
        const [first, second] = await Promise.all([
          buildDisclosure(before.info, before.renderer),
          buildDisclosure(after.info, after.renderer),
        ]);
        checkDisclosure(before, first);
        checkDisclosure(after, second);

        const same = sameConsentFacts(expectedRecipients(before), expectedRecipients(after));
        expect(
          first.fingerprint === second.fingerprint,
          `fingerprints must be equal exactly when the consent facts are equal (facts ${same ? 'equal' : 'differ'})`,
        ).toBe(same);
      }),
    );
  });
});
