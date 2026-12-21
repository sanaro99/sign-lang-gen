import { describe, expect, it } from 'vitest';
import { compileTimeDefines, manifestDescription, parseArgs, parseServiceUrl, serviceOrigin } from '../scripts/build.mjs';

describe('hosted service build options', () => {
  it('keeps the loopback origin by default', () => {
    expect(serviceOrigin(8788)).toBe('http://127.0.0.1:8788');
    expect(compileTimeDefines('demo', 8788).__SLG_ACCESS_TOKEN__).toBe('""');
  });

  it('uses an https service URL and the token when given', () => {
    const d = compileTimeDefines('demo', 8788, { serviceUrl: 'https://1-2-3-4.sslip.io', accessToken: 'abc' });
    expect(d.__SLG_SERVICE_ORIGIN__).toBe('"https://1-2-3-4.sslip.io"');
    expect(d.__SLG_ACCESS_TOKEN__).toBe('"abc"');
  });

  it('refuses plain http, paths and credentials', () => {
    for (const bad of ['http://example.com', 'https://example.com/api', 'https://u:p@example.com', 'nope']) {
      expect(() => parseServiceUrl(bad)).toThrow();
    }
    expect(parseServiceUrl('https://example.com:8443')).toBe('https://example.com:8443');
  });

  it('reads the options from flags or the environment', () => {
    const flags = parseArgs(['--flavor', 'demo', '--service-url', 'https://a.example', '--access-token', 't'], {});
    expect(flags).toMatchObject({ serviceUrl: 'https://a.example', accessToken: 't' });
    const env = parseArgs(['--flavor', 'demo'], { SLG_SERVICE_URL: 'https://b.example', SLG_ACCESS_TOKEN: 'u' });
    expect(env).toMatchObject({ serviceUrl: 'https://b.example', accessToken: 'u' });
  });

  it('marks hosted builds and says in the store description that audio leaves the computer', () => {
    expect(compileTimeDefines('demo', 8788).__SLG_HOSTED__).toBe('false');
    expect(compileTimeDefines('demo', 8788, { serviceUrl: 'https://a.example' }).__SLG_HOSTED__).toBe('true');
    expect(manifestDescription()).toMatch(/processed on this computer/);
    expect(manifestDescription('https://a.example')).not.toMatch(/this computer/);
    expect(manifestDescription('https://a.example')).toMatch(/sent to the GenSL server/);
  });

  it('takes a wake address only with a hosted server', () => {
    expect(compileTimeDefines('demo', 8788).__SLG_WAKE_URL__).toBe('""');
    const d = compileTimeDefines('demo', 8788, { serviceUrl: 'https://a.example', wakeUrl: 'https://w.example/' });
    expect(d.__SLG_WAKE_URL__).toBe('"https://w.example"');
    expect(() => compileTimeDefines('demo', 8788, { wakeUrl: 'https://w.example' })).toThrow(/service-url/);
    expect(() => compileTimeDefines('demo', 8788, { serviceUrl: 'https://a.example', wakeUrl: 'http://w.example' })).toThrow();
    expect(parseArgs(['--flavor', 'demo', '--wake-url', 'https://w.example'], {}).wakeUrl).toBe('https://w.example');
  });

  it('reads --store for a Chrome Web Store package', () => {
    expect(parseArgs(['--flavor', 'demo'], {}).store).toBe(false);
    expect(parseArgs(['--flavor', 'demo', '--store'], {}).store).toBe(true);
  });
});
