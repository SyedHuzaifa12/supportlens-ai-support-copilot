/**
 * Client-side refinement of ONE page of tickets returned by GET /api/v1/tickets. The API filters by status
 * and paginates (newest first); it has no search, priority filter or sort, so these apply to the loaded page
 * only and the UI says so.
 */
import { PRIORITY } from '../../lib/labels';
import type { TicketPriority, TicketSummary } from '../../types/api';

export type SortKey = 'created' | 'priority' | 'ref';
export interface ClientFilters {
  q: string;
  priority: TicketPriority | 'all';
  sort: SortKey;
  dir: 1 | -1;
}

export function matchesQuery(t: TicketSummary, q: string): boolean {
  const needle = q.trim().toLowerCase();
  if (!needle) return true;
  return `${t.ticket_ref} ${t.subject} ${t.customer_name} ${t.customer_ref} ${t.integration_key ?? ''}`
    .toLowerCase()
    .includes(needle);
}

export function applyClientFilters(items: TicketSummary[], f: ClientFilters): TicketSummary[] {
  const list = items.filter(
    (t) => matchesQuery(t, f.q) && (f.priority === 'all' || t.priority === f.priority),
  );
  const byCreated = (a: TicketSummary, b: TicketSummary) =>
    Date.parse(b.created_at) - Date.parse(a.created_at);
  const cmp: Record<SortKey, (a: TicketSummary, b: TicketSummary) => number> = {
    created: byCreated,
    priority: (a, b) => PRIORITY[a.priority].rank - PRIORITY[b.priority].rank || byCreated(a, b),
    ref: (a, b) => a.ticket_ref.localeCompare(b.ticket_ref),
  };
  const sorted = [...list].sort(cmp[f.sort]);
  return f.dir === 1 ? sorted : sorted.reverse();
}
