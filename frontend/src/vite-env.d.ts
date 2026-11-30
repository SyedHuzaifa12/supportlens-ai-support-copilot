/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string;
  /** Development only: X-Demo-User selector. Ignored (never sent) when Supabase auth is configured. */
  readonly VITE_DEMO_USER?: string;
  /** Public Supabase project URL, e.g. https://abcd1234.supabase.co. Enables the sign-in gate. */
  readonly VITE_SUPABASE_URL?: string;
  /** Public Supabase publishable (or legacy anon) key. Never the service-role/secret key. */
  readonly VITE_SUPABASE_PUBLISHABLE_KEY?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
