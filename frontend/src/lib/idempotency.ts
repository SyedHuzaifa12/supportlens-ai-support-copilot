/**
 * Client-generated idempotency keys for approval decisions. Matches the backend pattern
 * ^[A-Za-z0-9._:-]{8,100}$. A key is created once per decision attempt and reused only to retry that same
 * request after an ambiguous failure.
 */
export const IDEMPOTENCY_KEY_PATTERN = /^[A-Za-z0-9._:-]{8,100}$/;

function randomPart(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

export function newIdempotencyKey(decision: 'approve' | 'reject'): string {
  return `ui:${decision}:${randomPart()}`;
}
