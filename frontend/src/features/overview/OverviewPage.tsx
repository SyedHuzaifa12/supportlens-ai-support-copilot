import { useMemo } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Icon } from '../../components/Icon';
import { ErrorState, PriorityBadge, Skel } from '../../components/ui';
import { useAnalyses } from '../../hooks/analysisStore';
import { useLatestRuns } from '../../hooks/useLatestRuns';
import { useWorkspaceTickets } from '../../hooks/useTickets';
import { fmtAgo, fmtTime, plural } from '../../lib/format';
import { runStatusBadge } from '../../lib/labels';
import { deriveQueue } from './queue';

export default function OverviewPage() {
  const navigate = useNavigate();
  const tickets = useWorkspaceTickets();
  const analyses = useAnalyses();
  const unresolved = useMemo(() => tickets.items.filter((t) => t.status !== 'resolved'), [tickets.items]);
  const latest = useLatestRuns(unresolved);
  const queue = useMemo(() => deriveQueue(latest.items), [latest.items]);
  const activity = useMemo(
    () =>
      latest.items
        .flatMap((i) => (i.runs ?? []).map((r) => ({ run: r, ticket: i.ticket })))
        .sort((a, b) => Date.parse(b.run.created_at) - Date.parse(a.run.created_at))
        .slice(0, 6),
    [latest.items],
  );
  const count = (s: string) => tickets.items.filter((t) => t.status === s).length;
  const scope = tickets.complete
    ? `of ${plural(tickets.items.length, 'ticket')} in this workspace`
    : 'in the first 200 tickets';
  const today = new Date().toLocaleDateString('en-GB', {
    weekday: 'long',
    day: 'numeric',
    month: 'long',
    year: 'numeric',
  });
  const tile = (label: string, value: number | null, sub: string, to: string, attn?: boolean) => (
    <button type="button" className="metric metric-link" onClick={() => navigate(to)}>
      <span className="m-label">{label}</span>
      <span className={`m-value num ${attn ? 'attn' : ''}`}>
        {value === null ? <Skel w={40} h={28} /> : value}
      </span>
      <span className="m-scope">{sub}</span>
    </button>
  );
  const loaded = tickets.status === 'success';

  return (
    <div className="page scroll view-enter">
      <div className="page-head">
        <div>
          <h1 className="page-title">Overview</h1>
          <p className="page-sub">
            {today} ·{' '}
            {latest.loading || !loaded
              ? 'checking what needs you…'
              : queue.length
                ? `${plural(queue.length, 'item')} waiting on a person`
                : 'nothing waiting on a person'}
          </p>
        </div>
        <div className="page-actions">
          <button type="button" className="btn ghost" onClick={() => navigate('/architecture')}>
            <Icon name="network" />
            How SupportLens works
          </button>
          <button type="button" className="btn" onClick={() => navigate('/tickets')}>
            <Icon name="inbox" />
            All tickets
          </button>
        </div>
      </div>

      {[...analyses.pending.values()].map((p) => (
        <div key={p.ticketId} className="live-row" role="status">
          <Icon name="loader" className="spin" />
          <span className="grow">
            Analysis running for <b>{p.ticketRef}</b> (started{' '}
            {fmtTime(new Date(p.startedAt).toISOString(), { timeOnly: true })} UTC)
          </span>
          <button type="button" className="btn sm" onClick={() => navigate(`/tickets/${p.ticketId}`)}>
            Open ticket
          </button>
        </div>
      ))}

      {tickets.status === 'error' ? (
        <ErrorState error={tickets.error} onRetry={tickets.refetch} what="the workspace" />
      ) : (
        <>
          <section className="pane ov-metrics" aria-label="Ticket counts">
            {tile(
              'Open',
              loaded ? count('open') : null,
              scope,
              '/tickets?status=open',
              loaded && count('open') > 0,
            )}
            {tile('In progress', loaded ? count('in_progress') : null, scope, '/tickets?status=in_progress')}
            {tile('Escalated', loaded ? count('escalated') : null, scope, '/tickets?status=escalated')}
            {tile('Resolved', loaded ? count('resolved') : null, scope, '/tickets?status=resolved')}
          </section>
          <div className="cc-grid">
            <section className="pane span-7" aria-labelledby="q-h">
              <div className="pane-head">
                <h2 className="pane-title" id="q-h">
                  Awaiting human review
                </h2>
                <span className="pane-sub">
                  From the latest run of each unresolved ticket ({latest.checked} checked
                  {latest.truncated ? `, first ${latest.checked} only` : ''})
                </span>
              </div>
              {latest.loading || !loaded ? (
                <div className="pane-body" style={{ display: 'grid', gap: 12 }}>
                  <Skel w="70%" />
                  <Skel w="55%" />
                  <Skel w="62%" />
                </div>
              ) : queue.length ? (
                queue.map((q, i) => (
                  <button
                    key={`${q.ticket.id}-${i}`}
                    type="button"
                    className="queue-item"
                    onClick={() => navigate(`/tickets/${q.ticket.id}`)}
                  >
                    <span className="qi-ico" style={{ background: q.bg, color: q.tone }}>
                      <Icon name={q.icon} />
                    </span>
                    <span className="grow" style={{ minWidth: 0 }}>
                      <span className="qi-title">{q.title}</span>
                      <div className="qi-sub ellipsis">
                        {q.ticket.ticket_ref} · {q.ticket.subject}
                      </div>
                    </span>
                    <PriorityBadge priority={q.ticket.priority} />
                    <Icon name="chevR" size="sm" />
                  </button>
                ))
              ) : (
                <div className="pane-body">
                  <div className="empty">
                    <Icon name="checkCircle" />
                    <span>Nothing is waiting on a person. New items appear when an analysis finishes.</span>
                  </div>
                </div>
              )}
            </section>
            <section className="pane span-5" aria-labelledby="feed-h">
              <div className="pane-head">
                <h2 className="pane-title" id="feed-h">
                  Recent analysis runs
                </h2>
                <span className="pane-sub">Unresolved tickets · newest first</span>
              </div>
              <div className="pane-body" style={{ paddingTop: 4, paddingBottom: 4 }}>
                {latest.loading && !activity.length ? (
                  <div style={{ display: 'grid', gap: 12, padding: '8px 0' }}>
                    <Skel w="80%" />
                    <Skel w="70%" />
                  </div>
                ) : activity.length ? (
                  activity.map(({ run, ticket }) => {
                    const failed = run.status.startsWith('FAILED');
                    return (
                      <Link
                        key={run.run_id}
                        to={`/tickets/${ticket.id}?run=${run.run_id}`}
                        className="feed-item feed-link"
                      >
                        <span style={{ color: failed ? 'var(--danger)' : 'var(--success)', marginTop: 1 }}>
                          <Icon name={failed ? 'xCircle' : 'checkCircle'} size="sm" />
                        </span>
                        <div className="fi-body">
                          <b>{ticket.ticket_ref}</b> {runStatusBadge(run.status).label}
                          <div className="caption ellipsis">
                            {failed && run.error ? run.error.message : ticket.subject}
                          </div>
                        </div>
                        <span className="fi-time" title={`${fmtTime(run.created_at)} UTC`}>
                          {fmtAgo(run.created_at)}
                        </span>
                      </Link>
                    );
                  })
                ) : (
                  <div className="caption" style={{ padding: '10px 0' }}>
                    No analysis runs yet for unresolved tickets.
                  </div>
                )}
              </div>
              <div className="pane-foot">
                <button type="button" className="btn sm ghost" onClick={() => navigate('/audit')}>
                  <Icon name="shieldCheck" size="sm" />
                  Audit trail
                </button>
              </div>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
