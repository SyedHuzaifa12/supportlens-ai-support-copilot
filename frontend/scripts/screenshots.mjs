// Visual check against a running dev/preview server: captures pages at desktop, tablet and mobile widths and
// fails on console errors, uncaught exceptions or failed API requests. Uses an installed Chrome/Edge through
// playwright-core (no browser download).
//
//   SL_BASE=http://127.0.0.1:5173 node scripts/screenshots.mjs
import { mkdirSync } from 'node:fs';
import { chromium } from 'playwright-core';

const BASE = process.env.SL_BASE ?? 'http://127.0.0.1:5173';
const OUT = process.env.SL_OUT ?? 'screenshots';
const CHANNEL = process.env.SL_BROWSER ?? 'chrome';
mkdirSync(OUT, { recursive: true });

const tickets = await (await fetch(`${BASE}/api/v1/tickets?limit=200`)).json();
const byRef = Object.fromEntries(tickets.items.map((t) => [t.ticket_ref, t.id]));
const ns1001 = byRef['NS-1001'];
const ns1004 = byRef['NS-1004'];

const problems = [];
const browser = await chromium.launch({ channel: CHANNEL, headless: true });

async function shot(name, path, viewport, steps = async () => {}, opts = {}) {
  const ctx = await browser.newContext({
    viewport,
    colorScheme: opts.light ? 'light' : 'dark',
    reducedMotion: 'reduce',
  });
  if (opts.light) await ctx.addInitScript(() => localStorage.setItem('supportlens.theme', 'light'));
  const page = await ctx.newPage();
  page.on('console', (m) => {
    if (m.type() === 'error') problems.push(`${name}: console error: ${m.text()}`);
  });
  page.on('pageerror', (e) => problems.push(`${name}: page error: ${e.message}`));
  page.on('response', (r) => {
    if (r.url().includes('/api/') && r.status() >= 400)
      problems.push(`${name}: HTTP ${r.status()} ${r.url()}`);
  });
  await page.goto(`${BASE}${path}`, { waitUntil: 'networkidle' });
  await steps(page);
  await page.waitForTimeout(400);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
  if (overflow) problems.push(`${name}: horizontal page overflow at ${viewport.width}px`);
  await page.screenshot({ path: `${OUT}/${name}.png`, fullPage: opts.full ?? false });
  await ctx.close();
  console.log(`saved ${OUT}/${name}.png`);
}

const desktop = { width: 1440, height: 900 };
const tablet = { width: 820, height: 1180 };
const mobile = { width: 390, height: 844 };

await shot('desktop-overview', '/overview', desktop);
await shot('desktop-tickets', '/tickets', desktop);
await shot('desktop-investigation', `/tickets/${ns1001}`, desktop);

await shot('desktop-investigation-technical', `/tickets/${ns1001}`, desktop, async (p) => {
  await p
    .getByRole('button', { name: /Technical details/ })
    .first()
    .click();
  await p.waitForTimeout(300);
  await p.locator('#ws-tech').scrollIntoViewIfNeeded();
});
await shot('desktop-investigation-source', `/tickets/${ns1001}`, desktop, async (p) => {
  await p.locator('.ev-card').first().click();
  await p.waitForSelector('.drawer.open');
});
await shot('desktop-investigation-clarification', `/tickets/${ns1004}`, desktop);
await shot('desktop-architecture', '/architecture', desktop);
await shot('desktop-evaluation', '/evaluation', desktop);
await shot('desktop-knowledge', '/knowledge', desktop);
await shot('desktop-audit', '/audit', desktop);
await shot('desktop-investigation-light', `/tickets/${ns1001}`, desktop, async () => {}, { light: true });
await shot('tablet-investigation', `/tickets/${ns1001}`, tablet);
await shot('tablet-nav-drawer', '/tickets', tablet, async (p) => {
  await p.getByRole('button', { name: 'Open navigation' }).click();
  await p.waitForSelector('.drawer.open');
});
await shot('mobile-tickets', '/tickets', mobile);
await shot('mobile-investigation', `/tickets/${ns1001}`, mobile);
await shot('mobile-investigation-diagnosis', `/tickets/${ns1001}`, mobile, async (p) => {
  await p.locator('#sec-diagnosis').scrollIntoViewIfNeeded();
});
await shot('mobile-investigation-resolution', `/tickets/${ns1004}`, mobile, async (p) => {
  await p.locator('#sec-resolution').scrollIntoViewIfNeeded();
});
await shot('mobile-investigation-evidence', `/tickets/${ns1001}`, mobile, async (p) => {
  await p.locator('.ws-side').scrollIntoViewIfNeeded();
});
await shot('mobile-overview', '/overview', mobile);

await browser.close();
if (problems.length) {
  console.log(`\n${problems.length} problem(s):\n${problems.join('\n')}`);
  process.exitCode = 1;
} else {
  console.log('\nNo console errors, page errors, failed API requests or horizontal overflow.');
}
