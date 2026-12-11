import { defineConfig } from 'vitest/config';
import { compileTimeDefines, DEFAULT_SERVICE_PORT, parseFlavor } from './scripts/build.mjs';

// Unit and property tests compile against the same constants as the bundles.
// The default test flavor is `dev`, so dev-only modules are testable. Run with SLG_FLAVOR=demo
// to compile tests as the demo flavor. Bundle contents are checked on real builds, not here.
const flavor = parseFlavor(process.env['SLG_FLAVOR'] ?? 'dev');

export default defineConfig({
  define: compileTimeDefines(flavor, DEFAULT_SERVICE_PORT),
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts', 'test/**/*.test.ts'],
    // Playwright specs (task 21) run under Playwright, not Vitest.
    exclude: ['test/e2e/**', 'node_modules/**', 'dist/**'],
    setupFiles: ['test/setup/fast-check.ts'],
  },
});
