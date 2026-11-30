import { useMemo } from 'react';
import { TicketActions } from './TicketActions';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { Icon } from '../../components/Icon';
import { Empty, ErrorState, PriorityBadge, Skel, TicketStatusBadge } from '../../components/ui';
import { useTicketPage, useWorkspaceTickets } from '../../hooks/useTickets';
import { fmtAgo, fmtTime } from '../../lib/format';
import { PRIORITY } from '../../lib/labels';
import { TICKET_PRIORITIES, TICKET_STATUSES, type TicketPriority, type TicketStatus } from '../../types/api';
import { applyClientFilters, type SortKey } from './ticketFilters';

const PAGE_SIZE = 50;
const STATUS_TABS: [TicketStatus | 'all', string][] = [
  ['all', 'All'],
  ['open', 'Open'],
  ['in_progress', 'In progress'],
  ['escalated', 'Escalated'],
  ['resolved', 'Resolved'],
];

function parseStatus(v: string | null): TicketStatus | 'all' {
  return v && (TICKET_STATUSES as readonly string[]).includes(v) ? (v as TicketStatus) : 'all';
}
function parsePriority(v: string | null): TicketPriority | 'all' {
  return v && (TICKET_PRIORITIES as readonly string[]).includes(v) ? (v as TicketPriority) : 'all';
}
function parseSort(v: string | null): SortKey {
  return v === 'priority' || v === 'ref' ? v : 'created';
}

export default function TicketsPage() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const status = parseStatus(params.get('status'));
  const priority = parsePriority(params.get('priority'));
  const q = params.get('q') ?? '';
  const sort = parseSort(params.get('sort'));
  const dir: 1 | -1 = params.get('dir') === 'desc' ? -1 : 1;
  const offset = Math.max(0, Number(params.get('offset')) || 0);

  const page = useTicketPage(status, PAGE_SIZE, offset);
  const workspace = useWorkspaceTickets();
  const items = useMemo(() => page.data?.items ?? [], [page.data]);
  const shown = useMemo(
    () => applyClientFilters(items, { q, priority, sort, dir }),
    [items, q, priority, sort, dir],
  );

  const update = (patch: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    for (const [k, v] of Object.entries(patch)) {
      if (v === null || v === '' || v === 'all') next.delete(k);
      else next.set(k, v);
    }
    setParams(next, { replace: true });
  };
  const countFor = (s: TicketStatus | 'all') => {
    if (!workspace.complete) return null;
    return s === 'all' ? workspace.items.length : workspace.items.filter((t) => t.status === s).length;
  };
  const sortBtn = (k: SortKey, label: string) => (
    <button
      type="button"
      aria-pressed={sort === k}
      onClick={() =>
        update({ sort: k === 'created' ? null : k, dir: sort === k && dir === 1 ? 'desc' : null })
      }
    >
      {label}
      {sort === k && <Icon name={dir === 1 ? 'chevD' : 'chevU'} size="xs" />}
    </button>
  );
  const filtersActive = q !== '' || priority !== 'all' || status !== 'all';

  return (
    <div className="page scroll view-enter">
      <div className="page-head">
        <div>
          <h1 className="page-title">Tickets</h1>
          <p className="page-sub">Select a ticket to open its investigation.</p>
        </div>
        <TicketActions />
      </div>
      <div className="pane">
        <div className="toolbar">
          <div className="input" style={{ width: 'min(320px, 100%)' }}>
            <Icon name="search" size="sm" />
            <label className="sr-only" htmlFor="ticket-q">
              Search tickets on this page
            </label>
            <input
              id="ticket-q"
              placeholder="Search ref, subject or customer…"
              value={q}
              onChange={(e) => update({ q: e.target.value })}
              autoComplete="off"
            />
          </div>
          <div className="seg" role="group" aria-label="Status (filtered by the server)">
            {STATUS_TABS.map(([k, label]) => {
              const n = countFor(k);
              return (
                <button
                  key={k}
                  type="button"
                  aria-pressed={status === k}
                  onClick={() => update({ status: k, offset: null })}
                >
                  {label}
                  {n !== null && <span className="n">{n}</span>}
                </button>
              );
            })}
          </div>
          <span className="grow" />
          <label className="sr-only" htmlFor="prio-sel">
            Priority
          </label>
          <select
            className="select"
            id="prio-sel"
            value={priority}
            onChange={(e) => update({ priority: e.target.value })}
          >
            <option value="all">Any priority</option>
            {TICKET_PRIORITIES.map((p) => (
              <option key={p} value={p}>
                {PRIORITY[p].label}
              </option>
            ))}
          </select>
          {filtersActive && (
            <button
              type="button"
              className="btn sm ghost"
              onClick={() => setParams(new URLSearchParams(), { replace: true })}
            >
              <Icon name="x" size="sm" />
              Clear filters
            </button>
          )}
        </div>
        {page.status === 'error' ? (
          <div className="pane-body">
            <ErrorState error={page.error} onRetry={page.refetch} what="tickets" />
          </div>
        ) : (
          <div className="table-wrap">
            <table className="table tickets-table" aria-label="Tickets" aria-busy={page.status === 'loading'}>
              <thead>
                <tr>
                  <th className="hide-xs">{sortBtn('ref', 'Ticket')}</th>
                  <th>Subject</th>
                  <th className="hide-sm">Customer</th>
                  <th className="hide-sm">Integration</th>
                  <th>{sortBtn('priority', 'Priority')}</th>
                  <th>Status</th>
                  <th className="hide-sm">{sortBtn('created', 'Created')}</th>
                </tr>
              </thead>
              <tbody>
                {page.status === 'loading'
                  ? Array.from({ length: 6 }, (_, i) => (
                      <tr key={i}>
                        <td className="hide-xs">
                          <Skel w={58} />
                        </td>
                        <td>
                          <Skel w="70%" />
                        </td>
                        <td className="hide-sm">
                          <Skel w={110} />
                        </td>
                        <td className="hide-sm">
                          <Skel w={70} />
                        </td>
                        <td>
                          <Skel w={40} />
                        </td>
                        <td>
                          <Skel w={84} />
                        </td>
                        <td className="hide-sm">
                          <Skel w={60} />
                        </td>
                      </tr>
                    ))
                  : shown.map((t) => (
                      <tr
                        key={t.id}
                        className="clickable"
                        onClick={(e) => {
                          if ((e.target as HTMLElement).closest('a')) return;
                          navigate(`/tickets/${t.id}`);
                        }}
                      >
                        <td className="hide-xs">
                          <Link className="ticket-link" to={`/tickets/${t.id}`}>
                            {t.ticket_ref}
                          </Link>
                        </td>
                        <td className="subj">
                          <div className="case-subject ellipsis">
                            <Link className="row-link" to={`/tickets/${t.id}`}>
                              {t.subject}
                            </Link>
                          </div>
                          <div className="case-cust only-sm">
                            <span className="only-xs mono" style={{ fontSize: 10.5 }}>
                              {t.ticket_ref} ·{' '}
                            </span>
                            {t.customer_name}
                          </div>
                        </td>
                        <td className="hide-sm" style={{ whiteSpace: 'nowrap' }}>
                          {t.customer_name}
                          <div className="caption">{t.customer_ref}</div>
                        </td>
                        <td className="hide-sm">
                          {t.integration_key ? (
                            <span className="mono">{t.integration_key}</span>
                          ) : (
                            <span className="faint">—</span>
                          )}
                        </td>
                        <td>
                          <PriorityBadge priority={t.priority} />
                        </td>
                        <td>
                          <TicketStatusBadge status={t.status} />
                        </td>
                        <td
                          className="hide-sm"
                          style={{ whiteSpace: 'nowrap' }}
                          title={`${fmtTime(t.created_at)} UTC`}
                        >
                          {fmtAgo(t.created_at)}
                        </td>
                      </tr>
                    ))}
                {page.status === 'success' && shown.length === 0 && (
                  <tr>
                    <td colSpan={7} style={{ height: 'auto', padding: '28px 16px' }}>
                      {items.length === 0 ? (
                        <Empty
                          center
                          icon="inbox"
                          title={status === 'all' ? 'No tickets yet' : 'No tickets with this status'}
                        >
                          The API returned no tickets for this tenant{status === 'all' ? '' : ' and status'}.
                        </Empty>
                      ) : (
                        <Empty
                          center
                          icon="search"
                          title="No tickets match"
                          action={
                            <button
                              type="button"
                              className="btn sm"
                              onClick={() => update({ q: null, priority: null })}
                            >
                              <Icon name="x" size="sm" />
                              Clear search and priority
                            </button>
                          }
                        >
                          Search and the priority filter apply to the {items.length} tickets loaded on this
                          page.
                        </Empty>
                      )}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
        <div className="pane-foot">
          <span className="caption grow" aria-live="polite">
            {page.status === 'loading'
              ? 'Loading…'
              : page.data
                ? `Showing ${shown.length} of ${items.length} loaded (tickets ${offset + 1}–${offset + items.length}, newest first). Search, priority and sort apply to the loaded page.`
                : ''}
            {page.fetching && page.status !== 'loading' ? ' · refreshing…' : ''}
          </span>
          <button
            type="button"
            className="btn sm"
            disabled={offset === 0}
            onClick={() => update({ offset: String(Math.max(0, offset - PAGE_SIZE)) })}
          >
            <Icon name="chevL" size="sm" />
            Previous
          </button>
          <button
            type="button"
            className="btn sm"
            disabled={!page.data || items.length < PAGE_SIZE}
            onClick={() => update({ offset: String(offset + PAGE_SIZE) })}
          >
            Next
            <Icon name="chevR" size="sm" />
          </button>
        </div>
      </div>
      <p className="caption" style={{ marginTop: 10 }}>
        <Icon name="info" size="xs" /> Owner, SLA and last-update time are not returned by the API, so they
        are not shown.
      </p>
    </div>
  );
}
