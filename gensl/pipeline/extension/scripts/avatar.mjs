// Packages the Bruce signing avatar (avatar.html, bruce.glb and textures/ at the root of this repository)
// into an extension build. Adapted from kirosign extension/scripts/avatar.mjs (MIT-0).
//
// The avatar page loads three.js from a CDN and keeps its code in an inline <script type="module">.
// Manifest V3 forbids both (no remote code; extension pages run only 'self' scripts). This step:
//   1. extracts the inline module, bundles it with three.js r187 from node_modules (esbuild),
//   2. writes avatar.html without the import map, web fonts or inline script,
//   3. copies bruce.glb and textures/ as they are.
// The avatar's own code is otherwise unchanged. The MetaHuman files are copied only into dist/ (gitignored).
import { build } from 'esbuild';
import { cp, mkdir, readFile, writeFile, stat } from 'node:fs/promises';
import path from 'node:path';

/** The repository root (pipeline/extension/scripts -> ../../..), unless SLG_AVATAR_ROOT says otherwise.
 * @param {Readonly<Record<string, string | undefined>>} [env] */
export async function avatarRoot(env = process.env) {
  if (env.SLG_AVATAR_ROOT) return path.resolve(env.SLG_AVATAR_ROOT);
  return path.resolve(import.meta.dirname, '../../..');
}

/**
 * Splits avatar.html into a CSP-safe page and its module source. Pure, for tests.
 * @param {string} html
 * @returns {{ page: string, source: string }}
 */
export function splitAvatarPage(html) {
  const moduleRe = /<script type="module">([\s\S]*?)<\/script>/;
  const m = html.match(moduleRe);
  if (!m) throw new Error('avatar.html has no inline module script');
  const page = html
    .replace(/<script type="importmap">[\s\S]*?<\/script>\s*/, '')
    .replace(moduleRe, '<script type="module" src="avatar.js"></script>')
    .replace(/<link[^>]+fonts\.(googleapis|gstatic)\.com[^>]*>\s*/g, '');
  if (/<script(?![^>]*\bsrc=)[^>]*>/.test(page)) throw new Error('avatar.html still has an inline script');
  if (/https?:\/\/(cdn\.|fonts\.)/.test(page.replace(/<a [^>]*>/g, ''))) throw new Error('avatar.html still loads remote resources');
  return { page, source: m[1] ?? '' };
}

/**
 * @param {string} outDir
 * @param {{ root?: string, extensionRoot: string, dev?: boolean }} options
 */
export async function packageAvatar(outDir, { root, extensionRoot, dev = false }) {
  const src = root ?? (await avatarRoot());
  for (const f of ['avatar.html', 'bruce.glb', 'textures']) {
    try { await stat(path.join(src, f)); } catch {
      throw new Error(`Avatar files not found at ${src} (missing ${f}). Set SLG_AVATAR_ROOT.`);
    }
  }
  const dest = path.join(outDir, 'avatar');
  await mkdir(dest, { recursive: true });
  const { page, source } = splitAvatarPage(await readFile(path.join(src, 'avatar.html'), 'utf8'));
  await writeFile(path.join(dest, 'avatar.html'), page);
  await build({
    stdin: { contents: source, resolveDir: extensionRoot, sourcefile: 'avatar-inline.js', loader: 'js' },
    absWorkingDir: extensionRoot,
    nodePaths: [path.join(extensionRoot, 'node_modules')],
    bundle: true, format: 'esm', platform: 'browser', target: ['chrome120'],
    outfile: path.join(dest, 'avatar.js'),
    minifySyntax: true, minifyWhitespace: !dev, legalComments: 'eof', sourcemap: dev ? 'linked' : false,
    logLevel: 'warning',
  });
  await cp(path.join(src, 'bruce.glb'), path.join(dest, 'bruce.glb'));
  await cp(path.join(src, 'textures'), path.join(dest, 'textures'), { recursive: true });
  return dest;
}
