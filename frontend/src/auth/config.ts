/**
 * Public authentication settings (bundled into the browser JavaScript — public values only).
 *
 * Supabase sign-in is enabled when BOTH VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY are set. Without
 * them the app runs in local-development mode against a backend with AUTH_MODE=demo_header.
 *
 * The browser may only ever hold the project URL and the *publishable* (or legacy *anon*) key. A secret /
 * service-role key here would grant full database access to every visitor, so it is refused outright.
 */

export interface AuthConfig {
  enabled: boolean;
  url: string;
  publishableKey: string;
  /** Set when the configuration is unsafe or malformed; the app then refuses to start the sign-in flow. */
  problem: string | null;
}

function read(name: 'VITE_SUPABASE_URL' | 'VITE_SUPABASE_PUBLISHABLE_KEY'): string {
  const v = import.meta.env[name];
  return typeof v === 'string' ? v.trim() : '';
}

function base64UrlJson(segment: string): unknown {
  try {
    const b64 = segment.replace(/-/g, '+').replace(/_/g, '/');
    return JSON.parse(atob(b64 + '='.repeat((4 - (b64.length % 4)) % 4)));
  } catch {
    return null;
  }
}

/** True for Supabase secret keys (sb_secret_…) and legacy JWT keys whose role is service_role. */
export function looksLikeSecretKey(key: string): boolean {
  if (key.startsWith('sb_secret_')) return true;
  const parts = key.split('.');
  if (parts.length === 3 && parts[1]) {
    const payload = base64UrlJson(parts[1]);
    if (payload && typeof payload === 'object' && (payload as { role?: unknown }).role === 'service_role')
      return true;
  }
  return false;
}

export function resolveAuthConfig(url: string, publishableKey: string): AuthConfig {
  const enabled = Boolean(url || publishableKey);
  let problem: string | null = null;
  if (enabled && (!url || !publishableKey)) {
    problem = 'Sign-in is half-configured: set both VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY.';
  } else if (enabled && looksLikeSecretKey(publishableKey)) {
    problem =
      'Refusing to start: VITE_SUPABASE_PUBLISHABLE_KEY holds a secret/service-role key. Use the publishable key.';
  } else if (enabled && !/^https?:\/\/[A-Za-z0-9.-]+(:\d+)?$/.test(url)) {
    problem = 'VITE_SUPABASE_URL must be the project origin, e.g. https://abcd1234.supabase.co.';
  }
  return { enabled, url, publishableKey, problem };
}

export const authConfig: AuthConfig = resolveAuthConfig(
  read('VITE_SUPABASE_URL').replace(/\/+$/, ''),
  read('VITE_SUPABASE_PUBLISHABLE_KEY'),
);
