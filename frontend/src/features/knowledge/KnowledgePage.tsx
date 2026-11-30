import { useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { Icon } from '../../components/Icon';
import { Badge, Callout, Empty, ErrorState, KV, Skel } from '../../components/ui';
import { useLatestRuns } from '../../hooks/useLatestRuns';
import { useWorkspaceTickets } from '../../hooks/useTickets';
import { fmtScore, plural } from '../../lib/format';
import { useIdentity } from '../../hooks/useIdentity';
import { groupCitedDocuments } from './citedDocuments';
import { DocumentLibrary } from './DocumentLibrary';

export default function KnowledgePage() {
  const me = useIdentity();
  const inWorkspace = me.identity?.organization_kind === 'customer';
  const tickets = useWorkspaceTickets();
  const latest = useLatestRuns(tickets.items);
  const [params, setParams] = useSearchParams();
  const [q, setQ] = useState('');
  const docs = useMemo(
    () =>
      groupCitedDocuments(
        latest.items
          .filter((i) => i.detail && i.latest)
          .map((i) => ({
            ticket: i.ticket,
            runId: i.latest?.run_id ?? '',
            citations: i.detail?.knowledge_citations ?? [],
          })),
      ),
    [latest.items],
  );
  const shown = docs.filter((d) =>
    `${d.title} ${d.sourceId} ${d.type}`.toLowerCase().includes(q.trim().toLowerCase()),
  );
  const selId = params.get('doc') ?? shown[0]?.documentId ?? null;
  const sel = docs.find((d) => d.documentId === selId) ?? null;

  return (
    <div className="page scroll view-enter">
      <div className="page-head">
        <div>
          <h1 className="page-title">Knowledge</h1>
          <p className="page-sub">
            Runbooks, policies, FAQs, known issues and release notes. Only documents visible to this tenant,
            in effect and not superseded can be retrieved as evidence.
          </p>
        </div>
      </div>
      {inWorkspace && (
        <div className="mb-12">
          <DocumentLibrary />
        </div>
      )}
      <Callout icon="eyeOff" className="mb-12">
        {inWorkspace ? (
          <>
            <b>Cited documents.</b> Below: the workspace documents actually cited in the latest analysis of
            each ticket.
          </>
        ) : (
          <>
            <b>Browsing or searching the full demo knowledge base is not exposed by the API.</b> This page
            lists only the documents actually cited in the latest analysis run of each ticket (as returned in{' '}
            <span className="mono">knowledge_citations</span>), so documents never retrieved for these tickets
            do not appear here.
          </>
        )}
      </Callout>
      <div className="split">
        <section className="pane" style={{ minWidth: 0 }}>
          <div className="toolbar">
            <div className="input" style={{ width: 'min(300px, 100%)' }}>
              <Icon name="search" size="sm" />
              <label className="sr-only" htmlFor="kb-q">
                Filter cited documents
              </label>
              <input
                id="kb-q"
                placeholder="Filter cited documents…"
                value={q}
                onChange={(e) => setQ(e.target.value)}
                autoComplete="off"
              />
            </div>
          </div>
          {tickets.status === 'error' ? (
            <div className="pane-body">
              <ErrorState error={tickets.error} onRetry={tickets.refetch} what="tickets" />
            </div>
          ) : latest.loading || tickets.status === 'loading' ? (
            <div className="pane-body" style={{ display: 'grid', gap: 12 }} aria-busy="true">
              <Skel w="80%" />
              <Skel w="70%" />
              <Skel w="75%" />
            </div>
          ) : (
            <div className="table-wrap">
              <table className="table kb-table" aria-label="Documents cited in analysis runs">
                <thead>
                  <tr>
                    <th>Source</th>
                    <th>Type</th>
                    <th className="num">Cited for</th>
                  </tr>
                </thead>
                <tbody>
                  {shown.map((d) => (
                    <tr
                      key={d.documentId}
                      className={`doc-row clickable ${d.documentId === selId ? 'sel' : ''}`}
                      onClick={() => setParams({ doc: d.documentId }, { replace: true })}
                    >
                      <td>
                        <div className="doc-cell">
                          <b>
                            <button
                              type="button"
                              className="link-btn"
                              style={{ color: 'inherit', textDecoration: 'none' }}
                              onClick={(e) => {
                                e.stopPropagation();
                                setParams({ doc: d.documentId }, { replace: true });
                              }}
                            >
                              {d.title}
                            </button>
                          </b>
                          <span>
                            {d.sourceId}
                            {d.productVersion ? ` · v${d.productVersion}` : ''}
                          </span>
                        </div>
                      </td>
                      <td style={{ whiteSpace: 'nowrap' }}>{d.type}</td>
                      <td className="num">{plural(d.tickets.size, 'ticket')}</td>
                    </tr>
                  ))}
                  {shown.length === 0 && (
                    <tr>
                      <td colSpan={3} style={{ height: 'auto', padding: 24 }}>
                        <Empty
                          center
                          icon="book"
                          title={docs.length ? 'No cited document matches' : 'No knowledge citations yet'}
                        >
                          {docs.length
                            ? 'The filter applies to the cited documents listed here.'
                            : 'No analysis run of these tickets returned a knowledge citation.'}
                        </Empty>
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          )}
          <div className="pane-foot">
            <Icon name="lock" size="xs" />
            <span className="caption">
              Latest run of {plural(latest.checked, 'ticket')}
              {latest.truncated ? ' (first tickets only)' : ''}. Tenant visibility is enforced by the server.
            </span>
          </div>
        </section>
        <section className="pane" style={{ minWidth: 0 }} aria-label="Document detail">
          <div className="pane-head">
            <h2 className="pane-title">Source detail</h2>
          </div>
          {sel ? (
            <div className="pane-body" style={{ display: 'grid', gap: 14 }}>
              <div>
                <div className="row wrap" style={{ marginBottom: 6 }}>
                  <span className="mono faint">{sel.sourceId}</span>
                  <Badge tone="b-ok" icon="check">
                    Retrieved as evidence
                  </Badge>
                </div>
                <h3 style={{ font: '600 16px/22px var(--font-ui)' }}>{sel.title}</h3>
              </div>
              <KV
                rows={[
                  ['Type', sel.type],
                  ['Product version', sel.productVersion ?? 'Any'],
                  ['Integration', sel.integrationKey ?? 'Any'],
                  ['Document id', <span className="mono">{sel.documentId}</span>],
                ]}
              />
              <div>
                <div className="caption" style={{ marginBottom: 6 }}>
                  Cited sections ({sel.chunks.size})
                </div>
                <ul style={{ display: 'grid', gap: 10 }}>
                  {[...sel.chunks.values()].map((c) => (
                    <li key={c.chunk_id} className="kb-chunk">
                      <div className="row" style={{ gap: 6, font: 'var(--t-body-sm)' }}>
                        <Icon name="hash" size="xs" />
                        {c.section_path ?? 'Section not recorded'}
                        <span className="caption">· rerank {fmtScore(c.rerank_score ?? c.score)}</span>
                      </div>
                      <div
                        className="src-excerpt"
                        style={{ font: 'var(--t-body-sm)', padding: '8px 10px', marginTop: 6 }}
                      >
                        {c.excerpt}
                      </div>
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <div className="caption" style={{ marginBottom: 6 }}>
                  Cited for
                </div>
                <div className="row wrap">
                  {[...sel.tickets.values()].map(({ ticket, runId }) => (
                    <Link key={ticket.id} className="btn sm" to={`/tickets/${ticket.id}?run=${runId}`}>
                      {ticket.ticket_ref}
                    </Link>
                  ))}
                </div>
              </div>
              <p className="caption">
                Effective dates, supersession and visibility metadata are not returned by the API.
              </p>
            </div>
          ) : (
            <div className="pane-body">
              <div className="empty">
                <Icon name="file" />
                <span>Select a cited document to see its sections and where it was used.</span>
              </div>
            </div>
          )}
        </section>
      </div>

      <h2 className="section-label">
        How the retrieval corpus works{' '}
        <small>From the backend implementation and the retrieval report — not live data</small>
      </h2>
      <div className="two-col">
        <section className="pane">
          <div className="pane-head">
            <h3 className="pane-title">Eligibility — decided before ranking</h3>
          </div>
          <div className="pane-body" style={{ display: 'grid', gap: 8 }}>
            {[
              [
                'lock',
                'Visible to the tenant',
                'Global documents plus this tenant’s own private documents; another tenant’s private documents are never candidates.',
              ],
              ['history', 'Current versions only', 'Superseded document versions are excluded.'],
              [
                'clock',
                'In effect',
                'Documents not yet effective at the analysis time (as_of) are excluded.',
              ],
              [
                'filter',
                'Integration and product version',
                'Run-level filters from the ticket’s context narrow the candidates.',
              ],
            ].map(([ic, t, d]) => (
              <div key={t} className="guard-item">
                <Icon name={ic as 'lock'} size="sm" />
                <span>
                  <b>{t}.</b> {d}
                </span>
              </div>
            ))}
          </div>
        </section>
        <section className="pane">
          <div className="pane-head">
            <h3 className="pane-title">Ranking</h3>
            <span className="pane-sub">dense + BM25 → RRF → cross-encoder</span>
          </div>
          <div className="pane-body">
            <div className="pipeline" style={{ border: 0, padding: 0, background: 'transparent' }}>
              <span className="pipe-step">
                <b>Dense · pgvector</b>
                <span>bge-small-en-v1.5 · top 12</span>
              </span>
              <span className="pipe-arrow">+</span>
              <span className="pipe-step">
                <b>BM25</b>
                <span>top 12</span>
              </span>
              <span className="pipe-arrow">
                <Icon name="arrowR" size="xs" />
              </span>
              <span className="pipe-step">
                <b>RRF</b>
                <span>k = 60</span>
              </span>
              <span className="pipe-arrow">
                <Icon name="arrowR" size="xs" />
              </span>
              <span className="pipe-step">
                <b>Rerank</b>
                <span>ms-marco-MiniLM-L-6-v2</span>
              </span>
            </div>
            <p className="caption" style={{ marginTop: 10 }}>
              Report snapshot (<span className="mono">backend/reports/retrieval_eval.md</span>, 2026-11-18):
              15 documents, 55 chunks in the synthetic corpus.{' '}
              <Link to="/evaluation">Evaluation results</Link> · <Link to="/architecture">Architecture</Link>
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}
