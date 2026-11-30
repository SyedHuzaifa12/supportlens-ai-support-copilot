import { useMemo } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { getRunAudit, listTicketRuns } from '../../api/endpoints';
import { Icon } from '../../components/Icon';
import { Badge, Callout, Empty, ErrorState, Skel } from '../../components/ui';
import { qk, useApiQuery } from '../../hooks/useApiQuery';
import { useWorkspaceTickets } from '../../hooks/useTickets';
import { fmtTime, plural, shortId } from '../../lib/format';
import { auditLabel, auditTone, runStatusBadge } from '../../lib/labels';
import { FAMILIES, matchesFamily, type Family } from './auditFilters';

function payloadSummary(p: Record<string, unknown>): string {
  const keys = [
    'decision',
    'status',
    'reason',
    'required_role',
    'action_type',
    'disposition',
    'tool_name',
    'reason_code',
    'key_fingerprint',
  ];
  const parts = keys
    .filter(
      (k) => p[k] !== undefined && p[k] !== null && ['string', 'number', 'boolean'].includes(typeof p[k]),
    )
    .map((k) => `${k}: ${String(p[k])}`);
  return parts.join(' · ') || (Object.keys(p).length ? Object.keys(p).join(', ') : '—');
}

function outcome(t: string): [Parameters<typeof Badge>[0]['tone'], string] {
  if (
    t === 'action.execution_succeeded' ||
    t === 'action.approved' ||
    t === 'analysis.verification_completed'
  )
    return ['b-ok', 'OK'];
  if (t === 'action.rejected') return ['b-bad', 'Rejected'];
  if (t.endsWith('_failed') || t === 'action.decision_conflict') return ['b-bad', 'Failed'];
  if (t === 'action.approval_blocked' || t === 'analysis.tool_call_blocked') return ['b-bad', 'Blocked'];
  if (t === 'action.duplicate_request') return ['b-steel', 'No new effect'];
  if (t === 'action.proposed' || t === 'action.approval_requested') return ['b-warn', 'Pending'];
  return ['b-outline', '—'];
}

export default function AuditPage() {
  const [params, setParams] = useSearchParams();
  const tickets = useWorkspaceTickets();
  const ticketId = params.get('ticket') ?? tickets.items[0]?.id ?? null;
  const runsQ = useApiQuery(ticketId ? qk.ticketRuns(ticketId) : null, (s) =>
    listTicketRuns(ticketId ?? '', 20, s),
  );
  const runs = runsQ.data?.runs ?? [];
  const runId = params.get('run') ?? runs[0]?.run_id ?? null;
  const audit = useApiQuery(runId ? qk.audit(runId) : null, (s) => getRunAudit(runId ?? '', s));
  const family = (FAMILIES.find(([k]) => k === params.get('type'))?.[0] ?? 'all') as Family;
  const q = params.get('q') ?? '';

  const update = (patch: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    Object.entries(patch).forEach(([k, v]) => (v ? next.set(k, v) : next.delete(k)));
    setParams(next, { replace: true });
  };
  const events = useMemo(() => audit.data?.events ?? [], [audit.data]);
  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return events.filter(
      (e) =>
        matchesFamily(e, family) &&
        (!needle ||
          `${e.event_type} ${auditLabel(e.event_type)} ${JSON.stringify(e.payload)} ${e.actor_user_id ?? 'system'}`
            .toLowerCase()
            .includes(needle)),
    );
  }, [events, family, q]);
  const ticket = tickets.items.find((t) => t.id === ticketId);

  return (
    <div className="page scroll view-enter">
      <div className="page-head">
        <div>
          <h1 className="page-title">Audit</h1>
          <p className="page-sub">
            Append-only record of verification outcomes, proposals, human decisions and simulated executions.
            Records can’t be edited or deleted.
          </p>
        </div>
      </div>
      <Callout icon="info" className="mb-12">
        The API exposes the audit trail <b>per analysis run</b> (
        <span className="mono">GET /api/v1/runs/{'{run_id}'}/audit</span>). There is no tenant-wide audit
        search, so choose a ticket and one of its runs.
      </Callout>
      <section className="pane">
        <div className="toolbar">
          <label className="sr-only" htmlFor="aud-ticket">
            Ticket
          </label>
          <select
            id="aud-ticket"
            className="select"
            value={ticketId ?? ''}
            onChange={(e) => update({ ticket: e.target.value, run: null })}
            disabled={!tickets.items.length}
          >
            {tickets.items.map((t) => (
              <option key={t.id} value={t.id}>
                {t.ticket_ref} · {t.subject.slice(0, 48)}
              </option>
            ))}
          </select>
          <label className="sr-only" htmlFor="aud-run">
            Run
          </label>
          <select
            id="aud-run"
            className="select"
            value={runId ?? ''}
            onChange={(e) => update({ run: e.target.value })}
            disabled={!runs.length}
          >
            {runs.length === 0 && <option value="">No runs</option>}
            {runs.map((r, i) => (
              <option key={r.run_id} value={r.run_id}>
                {i === 0 ? 'Latest · ' : ''}
                {fmtTime(r.created_at)} · {runStatusBadge(r.status).label}
              </option>
            ))}
          </select>
          <div className="input" style={{ width: 'min(260px, 100%)' }}>
            <Icon name="search" size="sm" />
            <label className="sr-only" htmlFor="aud-q">
              Search this run’s audit events
            </label>
            <input
              id="aud-q"
              placeholder="Search events…"
              value={q}
              onChange={(e) => update({ q: e.target.value })}
              autoComplete="off"
            />
          </div>
          <div className="seg" role="group" aria-label="Event type">
            {FAMILIES.map(([k, l]) => (
              <button
                key={k}
                type="button"
                aria-pressed={family === k}
                onClick={() => update({ type: k === 'all' ? null : k })}
              >
                {l}
              </button>
            ))}
          </div>
        </div>
        {tickets.status === 'error' ? (
          <div className="pane-body">
            <ErrorState error={tickets.error} onRetry={tickets.refetch} what="tickets" />
          </div>
        ) : runsQ.status === 'error' ? (
          <div className="pane-body">
            <ErrorState error={runsQ.error} onRetry={runsQ.refetch} what="the run history" />
          </div>
        ) : audit.status === 'error' ? (
          <div className="pane-body">
            <ErrorState error={audit.error} onRetry={audit.refetch} what="the audit trail" />
          </div>
        ) : !ticketId ||
          tickets.status === 'loading' ||
          runsQ.status === 'loading' ||
          (runId && audit.status === 'loading') ? (
          <div className="pane-body" style={{ display: 'grid', gap: 12 }} aria-busy="true">
            <Skel w="70%" />
            <Skel w="60%" />
          </div>
        ) : !runId ? (
          <div className="pane-body">
            <Empty icon="history" title="This ticket has no analysis runs">
              Audit events are recorded per run. <Link to={`/tickets/${ticketId}`}>Open the ticket</Link> to
              run an analysis.
            </Empty>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="table" aria-label="Audit trail">
              <thead>
                <tr>
                  <th>Time (UTC)</th>
                  <th>Event</th>
                  <th>Actor</th>
                  <th className="hide-sm">Detail</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((e) => {
                  const tone = auditTone(e.event_type);
                  const [ot, ol] = outcome(e.event_type);
                  return (
                    <tr key={e.event_id}>
                      <td style={{ whiteSpace: 'nowrap', fontVariantNumeric: 'tabular-nums' }}>
                        {fmtTime(e.created_at, { sec: true })}
                      </td>
                      <td style={{ whiteSpace: 'nowrap' }} title={e.event_type}>
                        <span style={{ color: tone.color }}>
                          <Icon name={tone.icon} size="xs" />
                        </span>{' '}
                        {auditLabel(e.event_type)}
                      </td>
                      <td style={{ whiteSpace: 'nowrap' }} title={e.actor_user_id ?? undefined}>
                        {e.actor_user_id ? (
                          <>
                            <Icon name="user" size="xs" /> user {shortId(e.actor_user_id)}
                          </>
                        ) : (
                          'System'
                        )}
                      </td>
                      <td className="hide-sm" style={{ maxWidth: 420 }}>
                        <span
                          className="ellipsis"
                          style={{ display: 'block' }}
                          title={payloadSummary(e.payload)}
                        >
                          {payloadSummary(e.payload)}
                        </span>
                      </td>
                      <td>
                        <Badge tone={ot}>{ol}</Badge>
                      </td>
                    </tr>
                  );
                })}
                {rows.length === 0 && (
                  <tr>
                    <td colSpan={5} style={{ height: 'auto', padding: 24 }}>
                      {events.length === 0 ? (
                        <Empty center icon="shieldCheck" title="No audit events for this run">
                          Events are written when actions are proposed or decided and when guardrails block
                          something. Runs persisted before the approval workflow have none.
                        </Empty>
                      ) : (
                        <Empty
                          center
                          icon="search"
                          title="No audit records match"
                          action={
                            <button
                              type="button"
                              className="btn sm"
                              onClick={() => update({ q: null, type: null })}
                            >
                              <Icon name="x" size="sm" />
                              Clear filters
                            </button>
                          }
                        />
                      )}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
        <div className="pane-foot">
          <span className="caption grow">
            {runId && audit.data
              ? `${plural(events.length, 'record')} for run ${shortId(runId)}${ticket ? ` (${ticket.ticket_ref})` : ''} · oldest first, as returned`
              : ''}
          </span>
          {ticketId && runId && (
            <Link className="btn sm ghost" to={`/tickets/${ticketId}?run=${runId}`}>
              <Icon name="scan" size="sm" />
              Open investigation
            </Link>
          )}
        </div>
      </section>
      <p className="caption" style={{ marginTop: 10 }}>
        <Icon name="info" size="xs" /> Actors are shown as user ids: the API has no endpoint to resolve an id
        to a name.
      </p>
    </div>
  );
}
