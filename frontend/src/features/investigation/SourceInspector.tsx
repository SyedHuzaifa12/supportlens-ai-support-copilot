import { Icon } from '../../components/Icon';
import { Drawer } from '../../components/overlays';
import { KV } from '../../components/ui';
import { citedBy, ledgerTitle } from '../../lib/evidence';
import { fmtScore, fmtTime } from '../../lib/format';
import { EVIDENCE_TYPE_LABEL } from '../../lib/labels';
import { useEvidence } from './evidenceContext';

/** Drawer with exactly the fields the API returns for one evidence item. */
export function SourceInspector({
  evidenceId,
  onClose,
  onOpen,
}: {
  evidenceId: string | null;
  onClose: () => void;
  onOpen: (id: string) => void;
}) {
  const { run, ledger } = useEvidence();
  const item = evidenceId ? ledger.byId.get(evidenceId) : undefined;
  if (!evidenceId || !item) return null;
  const isK = item.kind === 'knowledge';
  const idx = ledger.items.indexOf(item);
  const prev = ledger.items[idx - 1];
  const next = ledger.items[idx + 1];
  const uses = citedBy(run, item.id);
  const v = run.verification;
  const issues = v?.issues.filter((i) => i.evidence_id === item.id) ?? [];
  const cited = uses.length > 0;

  const title = (
    <>
      <span className={`cite ${isK ? 'k' : 'e'}`} style={{ cursor: 'default', height: 22, fontSize: 12 }}>
        <Icon name={isK ? 'file' : 'database'} />
        {item.alias}
      </span>
      <div className="grow" style={{ minWidth: 0 }}>
        <div style={{ font: '600 14px/18px var(--font-ui)' }} className="ellipsis">
          {ledgerTitle(item)}
        </div>
        <div className="caption">{isK ? 'Knowledge source' : 'Customer data'}</div>
      </div>
    </>
  );
  const footer = (
    <>
      <button
        type="button"
        className="btn sm"
        disabled={!prev}
        onClick={() => prev && onOpen(prev.id)}
        aria-label="Previous evidence"
      >
        <Icon name="chevL" size="sm" />
        {prev?.alias}
      </button>
      <button
        type="button"
        className="btn sm"
        disabled={!next}
        onClick={() => next && onOpen(next.id)}
        aria-label="Next evidence"
      >
        {next?.alias}
        <Icon name="chevR" size="sm" />
      </button>
      <span className="grow" />
      <button type="button" className="btn sm" onClick={onClose} data-autofocus>
        Done
      </button>
    </>
  );
  return (
    <Drawer open label={`Source ${item.alias}`} title={title} onClose={onClose} footer={footer}>
      <div className="src-excerpt" style={{ ['--ek' as string]: isK ? 'var(--blue)' : 'var(--teal)' }}>
        {item.ref.excerpt}
      </div>
      {item.kind === 'customer' && (
        <div className="src-sec">
          <h3>
            <Icon name="target" size="sm" />
            Why it’s relevant
          </h3>
          <p className="muted" style={{ font: 'var(--t-body)' }}>
            {item.ref.relevance_note}
          </p>
        </div>
      )}
      <div className="src-sec">
        <h3>
          <Icon name="info" size="sm" />
          Source
        </h3>
        {item.kind === 'knowledge' ? (
          <KV
            rows={[
              ['Document', item.ref.document_title],
              ['Section', item.ref.section_path ?? '—'],
              ['Type', item.ref.document_type],
              ['Source id', <span className="mono">{item.ref.source_id}</span>],
              ['Integration', item.ref.integration_key ?? 'Any'],
              ['Product version', item.ref.product_version ?? 'Any'],
            ]}
          />
        ) : (
          <KV
            rows={[
              ['Kind', EVIDENCE_TYPE_LABEL[item.ref.evidence_type] ?? item.ref.evidence_type],
              ['Source', item.ref.source_label],
              [
                'Occurred',
                item.ref.occurred_at ? `${fmtTime(item.ref.occurred_at, { sec: true })} UTC` : '—',
              ],
              ['Access', 'Read-only · tenant-scoped by the server · masked before use'],
            ]}
          />
        )}
        {item.kind === 'customer' && item.ref.evidence_type === 'TICKET' && (
          <p className="caption" style={{ marginTop: 8 }}>
            The customer’s own ticket text is a claim, not a verified fact.
          </p>
        )}
      </div>
      <div className="src-sec">
        <h3>
          <Icon name="shield" size="sm" />
          Verification
        </h3>
        <div className="checks">
          {!v ? (
            <span className="check wait">
              <Icon name="dashed" />
              No verification record for this run
            </span>
          ) : (
            <>
              <span className={`check ${v.passed ? 'ok' : 'no'}`}>
                <Icon name={v.passed ? 'check' : 'x'} />
                Run-level grounding check {v.passed ? 'passed' : 'did not pass'} ({v.checked_evidence_ids}{' '}
                cited ids checked)
              </span>
              {cited ? (
                <span className="check ok">
                  <Icon name="check" />
                  This item is in the run’s evidence ledger and cited by the run
                </span>
              ) : (
                <span className="check wait">
                  <Icon name="minus" />
                  In the ledger; not cited directly
                </span>
              )}
              {issues.map((i) => (
                <span key={i.code + i.message} className="check no">
                  <Icon name="alert" />
                  {i.code}: {i.message}
                </span>
              ))}
            </>
          )}
        </div>
      </div>
      <div className="src-sec">
        <h3>
          <Icon name="link" size="sm" />
          Cited in this run <span className="caption">{uses.length}</span>
        </h3>
        {uses.length ? (
          <ul className="cited-by">
            {uses.map((u, i) => (
              <li key={i}>
                <span className="where">{u.where}</span>
                <span>{u.text}</span>
              </li>
            ))}
          </ul>
        ) : (
          <div className="caption">Not cited directly — available as supporting context.</div>
        )}
      </div>
      <details className="src-tech">
        <summary>
          <Icon name="chevR" size="sm" className="chev" />
          Technical details
        </summary>
        {item.kind === 'knowledge' ? (
          <KV
            rows={[
              ['Evidence id', <span className="mono">{item.ref.evidence_id}</span>],
              ['Chunk id', <span className="mono">{item.ref.chunk_id}</span>],
              ['Document id', <span className="mono">{item.ref.document_id}</span>],
              ['Final rank', `#${item.ref.final_rank}`],
              ['Dense rank', item.ref.dense_rank ? `#${item.ref.dense_rank}` : '—'],
              ['BM25 rank', item.ref.bm25_rank ? `#${item.ref.bm25_rank}` : '—'],
              ['RRF score', <span className="mono">{fmtScore(item.ref.rrf_score, 4)}</span>],
              ['Rerank score', `${fmtScore(item.ref.rerank_score)} (${item.ref.score_kind})`],
              ['Matched queries', String(item.ref.matched_queries)],
            ]}
          />
        ) : (
          <KV
            rows={[
              ['Evidence id', <span className="mono">{item.ref.evidence_id}</span>],
              ['Type', <span className="mono">{item.ref.evidence_type}</span>],
              ['Run', <span className="mono">{run.run_id}</span>],
              ['Scope', 'Tenant scope is server-derived; it is not returned to the browser'],
            ]}
          />
        )}
      </details>
    </Drawer>
  );
}
