/**
 * The production CSP (netlify.toml) allows inline script only by hash. If the theme pre-paint script in
 * index.html changes, its hash must change in netlify.toml too, or browsers will block it.
 */
import { describe, expect, it } from 'vitest';
import indexHtmlRaw from '../../index.html?raw';
import netlifyTomlRaw from '../../netlify.toml?raw';

const lf = (s: string) => s.replace(/\r\n/g, '\n');
const toml = lf(netlifyTomlRaw);
const csp = /Content-Security-Policy = "([^"]+)"/.exec(toml)?.[1] ?? '';

async function sha256(text: string): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return btoa(String.fromCharCode(...new Uint8Array(digest)));
}

describe('content security policy', () => {
  it('allows every inline script of index.html by its sha256 hash, never unsafe-inline', async () => {
    const scripts = [...lf(indexHtmlRaw).matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1] ?? '');
    expect(scripts.length).toBeGreaterThan(0);
    const scriptSrc = /script-src ([^;]+)/.exec(csp)?.[1] ?? '';
    expect(scriptSrc).not.toContain("'unsafe-inline'");
    for (const s of scripts) expect(scriptSrc).toContain(`'sha256-${await sha256(s)}'`);
  });

  it('forbids framing, plugins and foreign form targets', () => {
    expect(csp).toContain("frame-ancestors 'none'");
    expect(csp).toContain("object-src 'none'");
    expect(csp).toContain("form-action 'self'");
    expect(toml).toContain('X-Frame-Options = "DENY"');
  });
});
