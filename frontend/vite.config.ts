/// <reference types="vitest/config" />
import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * Local development talks to the FastAPI backend through the Vite dev-server proxy, so the browser stays
 * same-origin and the backend needs no CORS change. The proxy target is a dev-only, non-VITE_ setting and
 * is never bundled. With VITE_API_BASE_URL set (e.g. a deployed API origin) the app calls that origin
 * directly instead, and the API must list this site's origin in CORS_ALLOW_ORIGINS.
 */
function decodeJwtPayload(token: string): string {
  const part = token.split('.')[1];
  if (!part) return '';
  try {
    const decode = (globalThis as unknown as { atob: (s: string) => string }).atob;
    const b64 = part.replace(/-/g, '+').replace(/_/g, '/');
    return decode(b64 + '='.repeat((4 - (b64.length % 4)) % 4));
  } catch {
    return '';
  }
}

export default defineConfig(({ mode }) => {
  // '.' = the frontend directory (Vite resolves it against the working directory, like process.cwd()).
  // An exported SUPPORTLENS_API_PROXY_TARGET also wins over .env files because loadEnv merges the environment.
  const env = loadEnv(mode, '.', '');
  // Defence in depth (see src/auth/config.ts): never bundle a Supabase secret / service-role key.
  const publicKey = env.VITE_SUPABASE_PUBLISHABLE_KEY ?? '';
  if (publicKey.startsWith('sb_secret_') || /service_role/.test(decodeJwtPayload(publicKey))) {
    throw new Error(
      'VITE_SUPABASE_PUBLISHABLE_KEY holds a secret/service-role key. Use the publishable key; refusing to build.',
    );
  }
  const target = env.SUPPORTLENS_API_PROXY_TARGET || 'http://127.0.0.1:8000';
  const proxy = Object.fromEntries(
    ['/api', '/health', '/ready'].map((path) => [path, { target, changeOrigin: true }]),
  );
  return {
    plugins: [react()],
    server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
    preview: { host: '127.0.0.1', port: 4173, strictPort: true, proxy },
    build: { sourcemap: true, target: 'es2022' },
    test: {
      environment: 'jsdom',
      globals: true,
      setupFiles: ['./src/test/setup.ts'],
      css: false,
      restoreMocks: true,
    },
  };
});
