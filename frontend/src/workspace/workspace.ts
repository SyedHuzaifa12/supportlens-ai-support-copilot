/**
 * The selected workspace (organization) — a *selector* only.
 *
 * The id is sent as `X-Organization` on API calls; the server accepts it only if the signed-in account has an
 * active membership there, and derives the tenant, role and permissions itself. Nothing here grants access, so
 * remembering the last choice in localStorage is a convenience (wrapped in try/catch: storage may be blocked).
 * Changing workspace clears every cached API response so one workspace never shows another's data.
 */
import { useSyncExternalStore } from 'react';
import { queryCache } from '../hooks/queryCache';

const KEY = 'supportlens.workspace';
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function read(): string | null {
  try {
    const v = window.localStorage.getItem(KEY);
    return v && UUID.test(v) ? v : null;
  } catch {
    return null;
  }
}

let current: string | null = typeof window === 'undefined' ? null : read();
const listeners = new Set<() => void>();

export function getWorkspace(): string | null {
  return current;
}

/** `null` = the read-only demo workspace. */
export function setWorkspace(id: string | null): void {
  const next = id && UUID.test(id) ? id : null;
  if (next === current) return;
  current = next;
  try {
    if (next) window.localStorage.setItem(KEY, next);
    else window.localStorage.removeItem(KEY);
  } catch {
    /* storage blocked: the choice lasts for this page load only */
  }
  queryCache.clear();
  listeners.forEach((l) => l());
}

export function useWorkspaceId(): string | null {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    getWorkspace,
    getWorkspace,
  );
}
