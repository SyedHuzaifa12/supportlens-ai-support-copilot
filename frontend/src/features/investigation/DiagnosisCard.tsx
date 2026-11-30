import { useState } from 'react';
import { Icon } from '../../components/Icon';
import { Badge, Confidence, SpecBadge } from '../../components/ui';
import { SafeText } from '../../lib/SafeText';
import { DIAGNOSIS_STATUS, issueLabel } from '../../lib/labels';
import { plural } from '../../lib/format';
import type { AnalysisRunResponse, VerificationResult } from '../../types/api';
import { CiteGroup } from './Citations';

function Mk({ kind }: { kind: 'fact' | 'hyp' | 'unk' }) {
  return (
    <span className={`claim ${kind}`} style={{ padding: 0, display: 'inline' }} aria-hidden="true">
      <span className="mk" style={{ display: 'inline-block', margin: 0 }} />
    </span>
  );
}

export function VerifyLine({ v }: { v: VerificationResult | null | undefined }) {
  const [open, setOpen] = useState(false);
  if (!v) {
    return (
      <div className="verify-line">
        <Icon name="dashed" size="sm" />
        <span>No grounding-verification record for this run.</span>
      </div>
    );
  }
  const notes = [...v.policy_adjustments, ...v.warnings];
  const tone =
    v.disposition === 'WITHHELD' || !v.passed ? 'bad' : v.disposition === 'DOWNGRADED' ? 'warn' : 'ok';
  return (
    <>
      <div className={`verify-line vl-${tone}`}>
        <Icon name={tone === 'ok' ? 'shieldCheck' : 'alert'} size="sm" />
        <span>
          {v.passed ? 'Grounding check passed' : 'Grounding check failed'} —{' '}
          {plural(v.checked_evidence_ids, 'cited evidence id')} checked against this run’s ledger
          {v.disposition ? (
            <>
              {' · '}disposition <b>{v.disposition}</b>
            </>
          ) : (
            ' · disposition not recorded by this run'
          )}
          .
        </span>
        {(v.issues.length > 0 || notes.length > 0) && (
          <button type="button" className="link-btn" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
            {plural(v.issues.length + notes.length, 'finding')}
          </button>
        )}
      </div>
      {open && (
        <div style={{ padding: '0 16px 12px', background: 'var(--sunken)', display: 'grid', gap: 8 }}>
          {v.issues.map((i, n) => (
            <div key={`i${n}`} className="callout bad">
              <Icon name="xCircle" />
              <div>
                <b className="mono">{i.code}</b> — {i.message}
              </div>
            </div>
          ))}
          {notes.map((t, n) => (
            <div key={`n${n}`} className="callout warn">
              <Icon name="alert" />
              <div>{t}</div>
            </div>
          ))}
        </div>
      )}
    </>
  );
}

export function DiagnosisCard({
  run,
  onRerun,
  canRerun,
}: {
  run: AnalysisRunResponse;
  onRerun: () => void;
  canRerun: boolean;
}) {
  const [more, setMore] = useState(false);
  const D = run.diagnosis;
  if (!D) {
    const failed = run.status.startsWith('FAILED');
    return (
      <div className={`diag ${failed ? 'failed' : ''}`}>
        <div className="diag-top">
          <div className="row wrap">
            <Badge tone={failed ? 'b-bad' : 'b-outline'} icon={failed ? 'xCircle' : 'dashed'}>
              No diagnosis
            </Badge>
            {run.error && <span className="caption mono">{run.error.code}</span>}
          </div>
          <p className="diag-statement">
            {failed
              ? `This run stopped before a diagnosis was saved. ${run.error?.message ?? ''}`
              : 'This run has no diagnosis yet.'}
          </p>
          {failed && (
            <div className="row wrap">
              <button type="button" className="btn primary" onClick={onRerun} disabled={!canRerun}>
                <Icon name="refresh" />
                Re-run analysis
              </button>
              {run.error?.retryable === false && (
                <span className="caption">The server marked this failure as not retryable.</span>
              )}
            </div>
          )}
        </div>
        <VerifyLine v={run.verification} />
      </div>
    );
  }
  const abst = D.status === 'INSUFFICIENT_EVIDENCE';
  const review = D.status === 'NEEDS_HUMAN_REVIEW' || D.status === 'MULTIPLE_POSSIBLE_CAUSES';
  const contrary = D.hypotheses.filter((h) => h.contrary_evidence_ids.length || h.assumptions.length);
  const status = DIAGNOSIS_STATUS[D.status];
  return (
    <div className={`diag ${abst || review ? 'abstain' : 'prominent'}`}>
      <div className="diag-top">
        <div className="row wrap">
          {status && <SpecBadge spec={status} />}
          <Badge tone="b-outline" icon="target">
            {issueLabel(run.issue_category ?? run.classification?.issue_category)}
          </Badge>
          <Confidence value={D.overall_confidence} />
        </div>
        <p className="diag-statement">
          <SafeText text={D.summary} />
        </p>
        <div className="caption">
          <SafeText text={D.confidence_rationale} />
        </div>
      </div>
      <div className="diag-cols two">
        <div className="diag-col">
          <h4>
            <Mk kind="fact" />
            Confirmed by evidence
          </h4>
          {D.confirmed_facts.length ? (
            D.confirmed_facts.map((f, i) => (
              <div key={i} className="claim fact">
                <span className="mk" aria-hidden="true" />
                <span>
                  <span className="txt">
                    <SafeText text={f.statement} />
                  </span>
                  <CiteGroup ids={f.evidence_ids} />
                </span>
              </div>
            ))
          ) : (
            <div className="caption">No fact was confirmed by this customer’s records.</div>
          )}
        </div>
        <div className="diag-col">
          {abst ? (
            <>
              <h4>
                <Mk kind="unk" />
                Missing evidence
              </h4>
              {D.missing_evidence.map((m, i) => (
                <div key={i} className="claim unk">
                  <span className="mk" aria-hidden="true" />
                  <span className="txt">
                    <SafeText text={m} />
                  </span>
                </div>
              ))}
              {D.recommended_follow_up_questions.length > 0 && (
                <h4 className="later">
                  <Icon name="clarify" size="sm" />
                  Questions for the customer
                </h4>
              )}
              {D.recommended_follow_up_questions.map((m, i) => (
                <div key={`q${i}`} className="claim unk">
                  <span className="mk" aria-hidden="true" />
                  <span className="txt">
                    <SafeText text={m} />
                  </span>
                </div>
              ))}
            </>
          ) : (
            <>
              <h4>
                <Mk kind="hyp" />
                Likely explanation<span className="caption">inferred, not confirmed</span>
              </h4>
              {D.hypotheses.length ? (
                D.hypotheses.map((h, i) => (
                  <div key={i} className="claim hyp">
                    <span className="mk" aria-hidden="true" />
                    <span>
                      <span className="txt">
                        <b style={{ color: 'var(--text)', fontWeight: 600 }}>{h.title}</b>{' '}
                        <span className="caption">· {h.confidence.toLowerCase()} confidence</span>
                        <br />
                        <SafeText text={h.explanation} />
                      </span>
                      <CiteGroup ids={h.evidence_ids} />
                    </span>
                  </div>
                ))
              ) : (
                <div className="caption">No hypothesis beyond the confirmed facts.</div>
              )}
              {(D.missing_evidence.length > 0 || D.recommended_follow_up_questions.length > 0) && (
                <>
                  <h4 className="later">
                    <Mk kind="unk" />
                    Still unknown
                  </h4>
                  {[...D.missing_evidence, ...D.recommended_follow_up_questions].map((m, i) => (
                    <div key={i} className="claim unk">
                      <span className="mk" aria-hidden="true" />
                      <span className="txt">
                        <SafeText text={m} />
                      </span>
                    </div>
                  ))}
                </>
              )}
            </>
          )}
        </div>
      </div>
      {contrary.length > 0 && (
        <>
          <div className="diag-more">
            <button
              type="button"
              className="disclosure-btn"
              aria-expanded={more}
              onClick={() => setMore((m) => !m)}
            >
              <Icon name="chevR" size="sm" className="chev" />
              Contrary evidence and assumptions
            </button>
          </div>
          {more && (
            <div className="diag-sub">
              <div>
                <div className="caption" style={{ marginBottom: 6 }}>
                  Contrary evidence
                </div>
                {contrary.some((h) => h.contrary_evidence_ids.length) ? (
                  contrary
                    .filter((h) => h.contrary_evidence_ids.length)
                    .map((h, i) => (
                      <div key={i} className="alt">
                        <span className="muted">{h.title}</span>
                        <CiteGroup ids={h.contrary_evidence_ids} />
                      </div>
                    ))
                ) : (
                  <div className="caption">None cited.</div>
                )}
              </div>
              <div>
                <div className="caption" style={{ marginBottom: 6 }}>
                  Assumptions
                </div>
                {contrary
                  .flatMap((h) => h.assumptions)
                  .map((a, i) => (
                    <div key={i} className="alt">
                      <span className="faint">
                        <Icon name="info" size="xs" />
                      </span>
                      <span className="muted">
                        <SafeText text={a} />
                      </span>
                    </div>
                  ))}
              </div>
            </div>
          )}
        </>
      )}
      <VerifyLine v={run.verification} />
    </div>
  );
}
