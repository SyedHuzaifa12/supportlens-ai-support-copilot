import { listTickets } from '../api/endpoints';
import type { TicketStatus, TicketSummary } from '../types/api';
import { qk, useApiQuery } from './useApiQuery';

const NO_TICKETS: TicketSummary[] = [];

/** The API's maximum page size. Fewer items than this means the list is complete. */
export const MAX_PAGE = 200;

/**
 * Up to 200 tickets of the caller's tenant (newest first), used for workspace-level counts and the
 * command palette. `complete` is true only when the API returned fewer than the page size, i.e. the counts
 * cover every ticket; otherwise callers must label figures as "first 200".
 */
export function useWorkspaceTickets() {
  const q = useApiQuery(qk.tickets('all', MAX_PAGE, 0), (signal) => listTickets({ limit: MAX_PAGE }, signal));
  const items = q.data?.items ?? NO_TICKETS; // stable identity while loading
  return { ...q, items, complete: q.data ? q.data.items.length < MAX_PAGE : false };
}

export function useTicketPage(status: TicketStatus | 'all', limit: number, offset: number) {
  return useApiQuery(qk.tickets(status, limit, offset), (signal) =>
    listTickets({ status: status === 'all' ? undefined : status, limit, offset }, signal),
  );
}
