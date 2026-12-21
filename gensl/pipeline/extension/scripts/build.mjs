#!/usr/bin/env node
// Builds the extension for one flavor.
//
//   node scripts/build.mjs --flavor demo|dev [--port <1-65535>] [--service-url https://host] [--access-token T]
//     [--wake-url https://host] [--store]
//
// Output goes to dist/<flavor>/: content.js (classic script), sw.js (module service worker), and
// manifest.json rendered from manifest.template.json. The service port (proposed default 8787)
// can also come from the SLG_SERVICE_PORT environment variable; --port takes precedence.
// It sets both the manifest's only host permission and the SERVICE_ORIGIN constant.
// --service-url (or SLG_SERVICE_URL) points the extension at a hosted service instead (an https origin, no path;
// deploy/aws/README.md); the port is then ignored. --access-token (or SLG_ACCESS_TOKEN) is the shared token that
// service asks for; it is compiled into the bundle, so it only keeps strangers out, it is not a password.
// --wake-url (or SLG_WAKE_URL) is the function that switches a stopped hosted server on (deploy/aws/create-wake.sh).

import { build } from 'esbuild';
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs as parseCliArgs } from 'node:util';
import { packageAvatar } from './avatar.mjs';

/** @typedef {'demo' | 'dev'} Flavor */
/** @typedef {{ name: string, entry: string, format: 'iife' | 'esm' }} EntrySpec */

/** @type {readonly Flavor[]} */
export const FLAVORS = Object.freeze(['demo', 'dev']);
export const DEFAULT_SERVICE_PORT = 8788;   // 8787 is kirosign's; the two can run side by side
const SERVICE_HOST = '127.0.0.1';

export const EXTENSION_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TEMPLATE_PATH = path.join(EXTENSION_ROOT, 'manifest.template.json');

/**
 * Content scripts declared in the manifest must be classic scripts, so content.js is an IIFE.
 * The service worker is declared with "type": "module", so sw.js is ESM.
 * @type {readonly EntrySpec[]}
 */
export const DEFAULT_ENTRIES = Object.freeze([
  // Audio-driven overlay with the Bruce avatar (spec asl-interpreter-avatar). The caption-driven
  // November demo (src/content, src/sw) stays in the source tree and its tests, but is no longer built.
  { name: 'content', entry: 'src/v1/content.ts', format: 'iife' },
  // Runs in the page itself to read the caption track YouTube's player loads (captionsMain.ts).
  { name: 'captions', entry: 'src/v1/captionsMain.ts', format: 'iife' },
  // The audio worklet that copies the video's sound for listening (audioCapture.ts).
  { name: 'capture-worklet', entry: 'src/v1/captureWorklet.ts', format: 'iife' },
  { name: 'sw', entry: 'src/v1/sw.ts', format: 'esm' },
]);

/**
 * @param {unknown} value
 * @returns {Flavor}
 */
export function parseFlavor(value) {
  if (value === 'demo' || value === 'dev') return value;
  throw new Error(`Unknown flavor ${JSON.stringify(value)}. Use "demo" or "dev".`);
}

/**
 * @param {unknown} value a port as an integer or a string of digits
 * @returns {number}
 */
export function parsePort(value) {
  const text = typeof value === 'number' ? String(value) : value;
  if (typeof text !== 'string' || !/^\d{1,5}$/.test(text)) {
    throw new Error(`Invalid service port ${JSON.stringify(value)}. Use an integer from 1 to 65535.`);
  }
  const port = Number(text);
  if (port < 1 || port > 65535) {
    throw new Error(`Invalid service port ${JSON.stringify(value)}. Use an integer from 1 to 65535.`);
  }
  return port;
}

/**
 * The port is pinned because a Chrome match pattern without a port matches every port.
 * @param {number} port
 * @param {string} [serviceUrl] a hosted https origin; when set the port is not used
 */
export function serviceOrigin(port, serviceUrl) {
  if (serviceUrl) return parseServiceUrl(serviceUrl);
  return `http://${SERVICE_HOST}:${parsePort(port)}`;
}

/**
 * A hosted service origin: https only, no path, query or credentials.
 * @param {unknown} value
 * @returns {string}
 */
export function parseServiceUrl(value) {
  let url;
  try {
    url = new URL(String(value));
  } catch {
    throw new Error(`Invalid service URL ${JSON.stringify(value)}. Use https://<host>[:<port>].`);
  }
  const bare = url.pathname === '/' && !url.search && !url.hash && !url.username && !url.password;
  if (url.protocol !== 'https:' || !bare || !/^https:\/\/[^/]+\/?$/.test(String(value))) {
    throw new Error(`Invalid service URL ${JSON.stringify(value)}. Use https://<host>[:<port>] with no path.`);
  }
  return url.origin;
}

/**
 * Compile-time constants. Vitest uses the same map (vitest.config.ts).
 * @param {Flavor} flavor
 * @param {number} port
 * @param {{ serviceUrl?: string, accessToken?: string, wakeUrl?: string }} [hosted]
 * @returns {Record<string, string>}
 */
export function compileTimeDefines(flavor, port, { serviceUrl = '', accessToken = '', wakeUrl = '' } = {}) {
  if (wakeUrl && !serviceUrl) throw new Error('--wake-url needs --service-url: only a hosted server can be switched on.');
  return {
    __SLG_FLAVOR__: JSON.stringify(parseFlavor(flavor)),
    __SLG_DEV__: String(flavor === 'dev'),
    __SLG_SERVICE_ORIGIN__: JSON.stringify(serviceOrigin(port, serviceUrl)),
    __SLG_ACCESS_TOKEN__: JSON.stringify(String(accessToken)),
    __SLG_HOSTED__: String(Boolean(serviceUrl)),
    __SLG_WAKE_URL__: JSON.stringify(wakeUrl ? parseServiceUrl(wakeUrl) : ''),
  };
}

/**
 * Renders manifest.template.json. Every `{{TOKEN}}` must have a value.
 * @param {string} templateText
 * @param {Readonly<Record<string, string>>} values
 * @returns {unknown}
 */
export function renderManifest(templateText, values) {
  /** @param {unknown} node @returns {unknown} */
  const substitute = (node) => {
    if (typeof node === 'string') {
      return node.replace(/\{\{([A-Z_]+)\}\}/g, (token, key) => {
        const value = Object.hasOwn(values, key) ? values[key] : undefined;
        if (value === undefined) throw new Error(`No value for manifest template token ${token}.`);
        return value;
      });
    }
    if (Array.isArray(node)) return node.map(substitute);
    if (node !== null && typeof node === 'object') {
      return Object.fromEntries(Object.entries(node).map(([k, v]) => [k, substitute(v)]));
    }
    return node;
  };
  const rendered = substitute(JSON.parse(templateText));
  const leftover = JSON.stringify(rendered).match(/\{\{[^}]*\}\}/);
  if (leftover) throw new Error(`Unrendered manifest template token ${leftover[0]}.`);
  return rendered;
}

/**
 * The store description: where the audio goes depends on whether the build points at a hosted server.
 * @param {string} [serviceUrl]
 */
export function manifestDescription(serviceUrl = '') {
  return serviceUrl
    ? 'Experimental ASL signing avatar for YouTube videos. With your permission, the video\'s audio is sent to the GenSL server to be turned into signing.'
    : 'Experimental ASL signing avatar for YouTube videos, driven by each video\'s audio and processed on this computer.';
}

/**
 * Builds one flavor into `<outRoot>/<flavor>/`, replacing that directory.
 * @param {{ flavor: Flavor, port?: number, outRoot?: string, entries?: readonly EntrySpec[], avatar?: boolean,
 *   serviceUrl?: string, accessToken?: string, wakeUrl?: string, store?: boolean }} options
 *   `store`: a package for the Chrome Web Store, which assigns the extension's ID itself and refuses the
 *   manifest's pinned `key` on a new listing. The server must then also allow the store ID (extensionOrigin).
 * @returns {Promise<{ outDir: string, files: string[], origin: string }>}
 */
export async function buildExtension({
  flavor,
  port = DEFAULT_SERVICE_PORT,
  outRoot = path.join(EXTENSION_ROOT, 'dist'),
  entries = DEFAULT_ENTRIES,
  avatar = true,
  serviceUrl = '',
  accessToken = '',
  wakeUrl = '',
  store = false,
}) {
  const checkedFlavor = parseFlavor(flavor);
  const checkedPort = parsePort(port);
  const outDir = path.join(path.resolve(outRoot), checkedFlavor);
  const define = compileTimeDefines(checkedFlavor, checkedPort, { serviceUrl, accessToken, wakeUrl });

  await rm(outDir, { recursive: true, force: true });
  await mkdir(outDir, { recursive: true });

  for (const { name, entry, format } of entries) {
    await build({
      absWorkingDir: EXTENSION_ROOT,
      entryPoints: [path.resolve(EXTENSION_ROOT, entry)],
      outfile: path.join(outDir, `${name}.js`),
      format,
      bundle: true,
      platform: 'browser',
      target: ['chrome120'],
      define,
      // Syntax minification folds `if (__SLG_DEV__)` branches so that tree shaking drops
      // dev-only modules from the demo bundle. Whitespace and names stay readable.
      minifySyntax: true,
      minifyWhitespace: false,
      minifyIdentifiers: false,
      treeShaking: true,
      sourcemap: checkedFlavor === 'dev' ? 'linked' : false,
      logLevel: 'warning',
    });
  }

  const pkg = JSON.parse(await readFile(path.join(EXTENSION_ROOT, 'package.json'), 'utf8'));
  const manifest = renderManifest(await readFile(TEMPLATE_PATH, 'utf8'), {
    FLAVOR: checkedFlavor,
    VERSION: String(pkg.version),
    SERVICE_ORIGIN: serviceOrigin(checkedPort, serviceUrl),
    DESCRIPTION: manifestDescription(serviceUrl),
  });
  if (wakeUrl) /** @type {{ host_permissions: string[] }} */ (manifest).host_permissions.push(`${parseServiceUrl(wakeUrl)}/*`);
  if (store) delete /** @type {Record<string, unknown>} */ (manifest).key;
  await writeFile(path.join(outDir, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);

  if (avatar) await packageAvatar(outDir, { extensionRoot: EXTENSION_ROOT, dev: checkedFlavor === 'dev' });
  const files = [
    ...(avatar ? ['avatar'] : []),
    'manifest.json',
    ...entries.flatMap(({ name }) =>
      checkedFlavor === 'dev' ? [`${name}.js`, `${name}.js.map`] : [`${name}.js`],
    ),
  ].sort();
  return { outDir, files, origin: serviceOrigin(checkedPort, serviceUrl) };
}

/**
 * @param {readonly string[]} argv arguments after the script path
 * @param {Readonly<Record<string, string | undefined>>} [env]
 * @returns {{ flavor: Flavor, port: number, serviceUrl: string, accessToken: string, wakeUrl: string, store: boolean }}
 */
export function parseArgs(argv, env = process.env) {
  const { values } = parseCliArgs({
    args: [...argv],
    options: {
      flavor: { type: 'string' },
      port: { type: 'string' },
      'service-url': { type: 'string' },
      'access-token': { type: 'string' },
      'wake-url': { type: 'string' },
      store: { type: 'boolean' },
    },
    strict: true,
    allowPositionals: false,
  });
  if (values.flavor === undefined) throw new Error('Missing --flavor. Use --flavor demo or --flavor dev.');
  return {
    flavor: parseFlavor(values.flavor),
    port: parsePort(values.port ?? env['SLG_SERVICE_PORT'] ?? DEFAULT_SERVICE_PORT),
    serviceUrl: values['service-url'] ?? env['SLG_SERVICE_URL'] ?? '',
    accessToken: values['access-token'] ?? env['SLG_ACCESS_TOKEN'] ?? '',
    wakeUrl: values['wake-url'] ?? env['SLG_WAKE_URL'] ?? '',
    store: values.store ?? false,
  };
}

const invokedPath = process.argv[1];
if (invokedPath !== undefined && import.meta.url === pathToFileURL(path.resolve(invokedPath)).href) {
  try {
    const options = parseArgs(process.argv.slice(2));
    const { outDir, files } = await buildExtension(options);
    console.log(
      `Built ${options.flavor} flavor (service origin ${serviceOrigin(options.port, options.serviceUrl)}) into ` +
        `${path.relative(process.cwd(), outDir) || '.'}: ${files.join(', ')}`,
    );
  } catch (error) {
    console.error(`Build failed: ${error instanceof Error ? error.message : String(error)}`);
    process.exitCode = 1;
  }
}
