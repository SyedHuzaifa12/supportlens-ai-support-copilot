import { useEffect, useState } from 'react';
import { Icon } from '../../components/Icon';
import { useToast } from '../../components/toastContext';
import { useIdentity } from '../../hooks/useIdentity';
import { Badge, Callout, Empty, SkeletonBlock } from '../../components/ui';
import { SafeParagraphs, SafeText } from '../../lib/SafeText';
import { actionLabel } from '../../lib/labels';
import type { AnalysisRunResponse, ProposedActionView } from '../../types/api';
import { ActionCard } from './ActionReview';
import { CiteGroup } from './Citations';
import { isClarification } from './runView';

export function ResolutionSection({
  run,
  isLatest,
  onDecide,
  onRerun,
  canRerun,
}: {
  run: AnalysisRunResponse;
  isLatest: boolean;
  onDecide: (a: ProposedActionView, d: 'approve' | 'reject') => void;
  onRerun: () => void;
  canRerun: boolean;
}) {
  const identity = useIdentity();
  const decideBlockedReason = identity.canDecide
    ? null
    : (identity.notice ?? 'Deciding actions is not available for this session.');
  const R = run.resolution;
  if (!R) {
    if (run.status.startsWith('FAILED')) {
      return (
        <Empty
          icon="xCircle"
          title="No resolution"
          action={
            <button type="button" className="btn sm primary" onClick={onRerun} disabled={!canRerun}>
              <Icon name="refresh" size="sm" />
              Re-run analysis
            </button>
          }
        >
          The run stopped before next steps were drafted, so there is nothing to review or approve.
        </Empty>
      );
    }
    return (
      <Empty icon="clock" title="No resolution in this run">
        <SkeletonBlock />
      </Empty>
    );
  }
  const clar = isClarification(run);
  const escalation = run.escalation ?? { required: R.escalation_required, reason: R.escalation_reason };
  const draftOnly = run.proposed_actions.length === 0 && R.proposed_action;
  return (
    <>
      {clar && (
        <Callout tone="warn" className="mb-12">
          <b>No fix is proposed.</b> The evidence doesn’t support a root cause, so the next step is to ask the
          customer for specific details.
        </Callout>
      )}
      <div className="pane">
        <div className="pane-body res-pane">
          <div className={`escal ${escalation.required ? 'yes' : ''}`}>
            <Icon name={escalation.required ? 'flag' : 'info'} />
            <div>
              <b>{escalation.required ? 'Escalation recommended' : 'No escalation recommended'}</b>
              {escalation.reason ? (
                <>
                  {' '}
                  — <SafeText text={escalation.reason} />
                </>
              ) : null}
            </div>
          </div>
          <p style={{ font: 'var(--t-body)' }}>
            <SafeText text={R.resolution_summary} />
          </p>
          {R.troubleshooting_steps.length > 0 && (
            <ol className="steps-list">
              {R.troubleshooting_steps.map((s, i) => (
                <li key={i}>
                  <span>
                    <SafeText text={s} />
                  </span>
                </li>
              ))}
            </ol>
          )}
          <div className="caption row wrap" style={{ gap: 6 }}>
            {R.cited_evidence_ids.length ? (
              <>
                Evidence cited by this resolution:
                <CiteGroup ids={R.cited_evidence_ids} />
              </>
            ) : (
              'This resolution cites no evidence ids.'
            )}
          </div>
        </div>
      </div>
      {run.proposed_actions.length > 0 ? (
        <>
          <div className="sub-title">
            <Icon name="zap" size="sm" />
            Simulated actions
            <span className="caption">nothing runs until a human approves it on the server</span>
          </div>
          {run.proposed_actions.map((a) => (
            <ActionCard
              key={a.action_id}
              action={a}
              onDecide={onDecide}
              viewingEarlierRun={!isLatest}
              decideBlockedReason={decideBlockedReason}
            />
          ))}
        </>
      ) : draftOnly && R.proposed_action ? (
        <Callout icon="lock" className="mt-12">
          A <b>{actionLabel(R.proposed_action.action_type)}</b> was drafted, but no proposal was persisted for
          review (it did not pass verification, or the run predates the approval workflow), so there is
          nothing to approve.
        </Callout>
      ) : (
        <p className="caption mt-12">
          <Icon name="info" size="xs" /> No simulated action was proposed for this run.
        </p>
      )}
    </>
  );
}

/** The model's reply draft. Editing is local only: there is no draft endpoint. */
export function CustomerResponse({
  run,
  clarification,
}: {
  run: AnalysisRunResponse;
  clarification: boolean;
}) {
  const toast = useToast();
  const generated = run.resolution?.customer_reply_draft ?? '';
  const [text, setText] = useState(generated);
  const [editing, setEditing] = useState(false);
  useEffect(() => {
    setText(generated);
    setEditing(false);
  }, [run.run_id, generated]);
  if (!run.resolution) return null;
  const edited = text !== generated;
  const verified = run.verification?.passed === true && run.verification.disposition !== 'WITHHELD';

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      toast(
        'Copied to clipboard',
        'Citation chips are not included. Nothing was sent to the customer.',
        'info',
      );
    } catch {
      toast(
        'Copy failed',
        'The browser blocked clipboard access. Select the text and copy it manually.',
        'warn',
      );
    }
  };

  return (
    <section className="sec" id="sec-response" aria-labelledby="h-resp">
      <div className="sec-head">
        <h2 className="sec-title" id="h-resp">
          Suggested customer {clarification ? 'clarification request' : 'response'}
        </h2>
        {edited ? (
          <Badge tone="b-warn" icon="pencil">
            Local draft — not saved to the backend · not re-verified
          </Badge>
        ) : verified ? (
          <Badge tone="b-ok" icon="shieldCheck">
            Run passed grounding checks
          </Badge>
        ) : null}
      </div>
      <div className="draft">
        <div className="draft-head">
          <span className="caption grow">
            To {run.context_summary?.customer_ref ?? 'the customer'} · draft (not sent)
          </span>
          {!editing && (
            <>
              <button type="button" className="btn sm ghost" onClick={() => setEditing(true)}>
                <Icon name="pencil" size="sm" />
                Edit locally
              </button>
              <button type="button" className="btn sm ghost" onClick={copy}>
                <Icon name="copy" size="sm" />
                Copy
              </button>
            </>
          )}
        </div>
        {editing ? (
          <div style={{ padding: 10 }}>
            <label className="sr-only" htmlFor="draft-ta">
              Edit response draft (local only)
            </label>
            <textarea
              id="draft-ta"
              className="textarea"
              rows={12}
              value={text}
              onChange={(e) => setText(e.target.value)}
              data-autofocus
            />
            <div className="row wrap" style={{ marginTop: 8 }}>
              <button type="button" className="btn sm primary" onClick={() => setEditing(false)}>
                <Icon name="check" size="sm" />
                Done editing
              </button>
              <span className="grow" />
              <button
                type="button"
                className="btn sm ghost"
                onClick={() => setText(generated)}
                disabled={!edited}
              >
                <Icon name="undo" size="sm" />
                Revert to generated
              </button>
            </div>
            <div className="caption" style={{ marginTop: 8 }}>
              Edits stay in this browser tab only. The backend has no draft endpoint, so they are not saved,
              audited or re-verified.
            </div>
          </div>
        ) : (
          <div className="draft-body">
            <SafeParagraphs text={text} />
          </div>
        )}
      </div>
      <div className="res-foot">
        <span className="caption grow">
          <Icon name="info" size="xs" /> Sending replies, recording clarification requests and manual
          escalation are not available in this backend build — copy the draft into your ticketing tool.
        </span>
      </div>
    </section>
  );
}
