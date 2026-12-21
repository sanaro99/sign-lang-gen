// Compile-time constants replaced by esbuild (scripts/build.mjs compileTimeDefines).
declare const __SLG_DEV__: boolean;
declare const __SLG_FLAVOR__: 'demo' | 'dev';
declare const __SLG_SERVICE_ORIGIN__: string;
declare const __SLG_ACCESS_TOKEN__: string;
/** True when the build points at a hosted server (--service-url), not the service on this computer. */
declare const __SLG_HOSTED__: boolean;
/** Address that switches a hosted server on when it is off (--wake-url), or ''. */
declare const __SLG_WAKE_URL__: string;
