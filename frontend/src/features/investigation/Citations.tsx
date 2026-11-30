import { useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Icon } from '../../components/Icon';
import { ledgerExcerpt, ledgerTitle } from '../../lib/evidence';
import { EVIDENCE_TYPE_LABEL } from '../../lib/labels';
import { useEvidence } from './evidenceContext';

/** A citation chip: E-aliases (customer evidence, teal) and K-aliases (knowledge, blue). */
export function Cite({ id }: { id: string }) {
  const { ledger, openSource } = useEvidence();
  const item = ledger.byId.get(id);
  const btn = useRef<HTMLButtonElement>(null);
  const [pop, setPop] = useState<{ left: number; top: number } | null>(null);
  const timer = useRef<number | undefined>(undefined);

  if (!item) {
    return (
      <span className="cite bad" title={`Cited id ${id} is not in this run's evidence ledger`}>
        <Icon name="alert" />?<span className="sr-only"> unknown evidence {id}</span>
      </span>
    );
  }
  const show = () => {
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      const r = btn.current?.getBoundingClientRect();
      if (!r) return;
      const w = 320;
      const left = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), window.innerWidth - w - 8);
      const top = r.bottom + 160 > window.innerHeight ? r.top - 158 : r.bottom + 8;
      setPop({ left, top });
    }, 250);
  };
  const hide = () => {
    window.clearTimeout(timer.current);
    setPop(null);
  };
  const isK = item.kind === 'knowledge';
  return (
    <>
      <button
        ref={btn}
        type="button"
        className={`cite ${isK ? 'k' : 'e'}`}
        onClick={() => {
          hide();
          openSource(id);
        }}
        onMouseEnter={show}
        onMouseLeave={hide}
        onFocus={show}
        onBlur={hide}
        aria-label={`Evidence ${item.alias}: ${ledgerTitle(item)} — open source`}
      >
        <Icon name={isK ? 'file' : 'database'} />
        {item.alias}
      </button>
      {pop &&
        createPortal(
          <div className="popover show" role="tooltip" style={{ left: pop.left, top: pop.top }}>
            <div className="p-head">
              <span className={`badge ${isK ? 'b-info' : 'b-teal'} plain`}>
                {isK ? 'Knowledge' : 'Customer evidence'}
              </span>
              <span className="id">{item.alias}</span>
            </div>
            <div style={{ fontWeight: 600, marginBottom: 4 }}>{ledgerTitle(item)}</div>
            <div className="caption" style={{ marginBottom: 6 }}>
              {item.kind === 'knowledge'
                ? `${item.ref.section_path ?? item.ref.source_id} · ${item.ref.document_type}`
                : (EVIDENCE_TYPE_LABEL[item.ref.evidence_type] ?? item.ref.evidence_type)}
            </div>
            <div className="p-ex">{ledgerExcerpt(item)}</div>
            <div className="p-hint">Click or press Enter to open the source inspector</div>
          </div>,
          document.body,
        )}
    </>
  );
}

export function CiteGroup({ ids }: { ids: string[] }) {
  if (!ids.length) return null;
  return (
    <span className="cite-group">
      {ids.map((id) => (
        <Cite key={id} id={id} />
      ))}
    </span>
  );
}
