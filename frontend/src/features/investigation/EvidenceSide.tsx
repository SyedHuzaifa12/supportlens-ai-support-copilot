import { Icon } from '../../components/Icon';
import { type LedgerItem, ledgerExcerpt, ledgerTitle } from '../../lib/evidence';
import { EVIDENCE_TYPE_LABEL } from '../../lib/labels';
import { fmtTime, plural } from '../../lib/format';
import { useEvidence } from './evidenceContext';

function EvCard({ item }: { item: LedgerItem }) {
  const { openSource, selectedId } = useEvidence();
  const isK = item.kind === 'knowledge';
  return (
    <button
      type="button"
      className={`ev-card ev-kind-${isK ? 'k' : 'e'}${selectedId === item.id ? ' sel' : ''}`}
      onClick={() => openSource(item.id)}
      id={`evc-${item.alias}`}
      aria-label={`Inspect ${item.alias}: ${ledgerTitle(item)}`}
    >
      <span className="ec-top">
        <span className={`cite ${isK ? 'k' : 'e'}`} style={{ cursor: 'inherit' }}>
          <Icon name={isK ? 'file' : 'database'} />
          {item.alias}
        </span>
        <span className="ec-title">{ledgerTitle(item)}</span>
      </span>
      {item.kind === 'knowledge' ? (
        <span className="caption">
          {item.ref.section_path ?? item.ref.source_id} · {item.ref.document_type}
          {item.ref.product_version ? ` · v${item.ref.product_version}` : ''}
        </span>
      ) : (
        <span className="caption">
          {EVIDENCE_TYPE_LABEL[item.ref.evidence_type] ?? item.ref.evidence_type}
          {item.ref.occurred_at ? ` · ${fmtTime(item.ref.occurred_at)} UTC` : ''}
        </span>
      )}
      <span className="ec-ex">{ledgerExcerpt(item)}</span>
    </button>
  );
}

export function EvidenceSide({ verified, failed }: { verified: boolean; failed: boolean }) {
  const { ledger } = useEvidence();
  const group = (title: string, sub: string, list: LedgerItem[], emptyText: string) => (
    <div className="ev-group">
      <div className="ev-group-head">
        <span className="gh-title">{title}</span>
        <span className="gh-sub">{sub}</span>
      </div>
      {list.length ? (
        list.map((i) => <EvCard key={i.id} item={i} />)
      ) : (
        <div className="empty" style={{ marginBottom: 10 }}>
          {emptyText}
        </div>
      )}
    </div>
  );
  return (
    <>
      <div className="side-head">
        <h2 className="pane-title">Evidence</h2>
        <span className="caption">{plural(ledger.items.length, 'item')}</span>
      </div>
      <p className="side-intro">
        What the diagnosis rests on, as returned for this run. Select an item or a citation to see its source.
      </p>
      {group(
        'Customer data',
        'read-only, this customer only',
        ledger.customer,
        failed ? 'No customer evidence was saved for this failed run.' : 'No customer evidence in this run.',
      )}
      {group(
        'Knowledge sources',
        'eligible documents only',
        ledger.knowledge,
        failed ? 'Not saved for this failed run.' : 'No knowledge chunk was returned for this run.',
      )}
      <div className="side-foot caption">
        {verified ? (
          <>
            <Icon name="shieldCheck" size="xs" /> The grounding verifier checked this run’s cited ids against
            this ledger.
          </>
        ) : failed ? (
          'Partial evidence from a failed run — not verified.'
        ) : (
          'No passing verification record for this run.'
        )}
      </div>
    </>
  );
}
