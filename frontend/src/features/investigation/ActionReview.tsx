import { useState } from 'react';
import { ApiError, isApiError } from '../../api/client';
import { decideAction } from '../../api/endpoints';
import { Icon } from '../../components/Icon';
import { Modal } from '../../components/overlays';
import { useToast } from '../../components/toastContext';
import { Badge, SimulatedNotice, SpecBadge } from '../../components/ui';
import { queryCache } from '../../hooks/queryCache';
import { qk } from '../../hooks/useApiQuery';
import { fmtTime, shortId } from '../../lib/format';
import { newIdempotencyKey } from '../../lib/idempotency';
import { actionLabel, approvalBadge, requiredRole } from '../../lib/labels';
import type { ActionDecisionResponse, ProposedActionView } from '../../types/api';

function Params({ params }: { params: Record<string, unknown> }) {
  return (
    <dl className="kv">
      {Object.entries(params).map(([k, v]) => (
        <div key={k} style={{ display: 'contents' }}>
          <dt className="mono" style={{ fontSize: 11 }}>
            {k}
          </dt>
          <dd className={typeof v === 'string' && /^[0-9a-f-]{36}$/i.test(v) ? 'mono' : ''}>
            {typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean'
              ? String(v)
              : JSON.stringify(v)}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function ResultSummary({ result }: { result: Record<string, unknown> }) {
  const entries = Object.entries(result).filter(
    ([, v]) => v === null || ['string', 'number', 'boolean'].includes(typeof v),
  );
  if (!entries.length) return null;
  return (
    <div className="code-box">
      <div className="cb-head">
        <Icon name="eyeOff" size="xs" />
        Simulated execution result (server summary)
      </div>
      <pre>
        {entries.map(([k, v]) => (
          <span key={k}>
            <span className="k">{k}</span>: {String(v)}
            {'\n'}
          </span>
        ))}
      </pre>
    </div>
  );
}

export function ActionCard({
  action,
  onDecide,
  viewingEarlierRun,
  decideBlockedReason = null,
}: {
  action: ProposedActionView;
  onDecide: (a: ProposedActionView, d: 'approve' | 'reject') => void;
  viewingEarlierRun: boolean;
  /** Set when the server will not let this caller decide (e.g. read-only public demo). */
  decideBlockedReason?: string | null;
}) {
  const st = action.approval_status;
  const badge = approvalBadge(st);
  const cls =
    st === 'pending'
      ? 'pending'
      : st === 'executed' || st === 'approved'
        ? 'executed'
        : st === 'rejected'
          ? 'rejected'
          : 'blocked';
  return (
    <div className={`action-card ${cls}`} id={`act-${action.action_id}`}>
      <div className="ac-head">
        <span className="ac-title">{actionLabel(action.action_type)}</span>
        <span className="mono caption">{action.action_type}</span>
        <span className="grow" />
        <SpecBadge spec={badge} />
      </div>
      <div className="ac-body">
        <SimulatedNotice compact />
        <Params params={action.parameters} />
        <div>
          <span className="faint">Why.</span> {action.rationale}
        </div>
        <div className="row wrap">
          <Badge tone="b-outline">Risk: {action.risk_level}</Badge>
          <span className="caption">
            Approval requires {requiredRole(action.risk_level)} (checked by the server)
          </span>
        </div>
        {st === 'rejected' && (
          <div className="callout bad">
            <Icon name="x" />
            <div>
              <b>Rejected</b> {action.decided_at ? `at ${fmtTime(action.decided_at)} UTC` : ''}
              {action.decided_by ? ` by user ${shortId(action.decided_by)}` : ''} — “
              {action.decision_reason ?? 'no reason recorded'}”
              <br />
              <span className="caption">Nothing was executed.</span>
            </div>
          </div>
        )}
        {(st === 'executed' || st === 'approved') && (
          <div className="callout ok">
            <Icon name="checkCircle" />
            <div>
              <b>{st === 'executed' ? 'Simulated execution recorded' : 'Approved'}</b>
              {action.decided_at ? ` — approved ${fmtTime(action.decided_at)} UTC` : ''}
              {action.decided_by ? ` by user ${shortId(action.decided_by)}` : ''}
              {action.decision_reason ? ` — “${action.decision_reason}”` : ''}
              <br />
              <span className="caption">
                Local database simulation only; no CRM, email or external system was contacted.
              </span>
            </div>
          </div>
        )}
        {st === 'failed' && (
          <div className="callout bad">
            <Icon name="xCircle" />
            <div>
              <b>The simulated execution failed.</b> It is never retried automatically; start a new analysis
              instead.
            </div>
          </div>
        )}
        {action.execution_result && <ResultSummary result={action.execution_result} />}
      </div>
      {st === 'pending' && (
        <div className="ac-foot">
          <button
            type="button"
            className="btn primary"
            onClick={() => onDecide(action, 'approve')}
            disabled={decideBlockedReason !== null}
          >
            <Icon name="check" />
            Approve…
          </button>
          <button
            type="button"
            className="btn danger"
            onClick={() => onDecide(action, 'reject')}
            disabled={decideBlockedReason !== null}
          >
            <Icon name="x" />
            Reject…
          </button>
          {decideBlockedReason && (
            <span className="caption" role="note">
              <Icon name="lock" size="xs" /> {decideBlockedReason}
            </span>
          )}
          {viewingEarlierRun && <span className="caption">This action belongs to an earlier run.</span>}
        </div>
      )}
    </div>
  );
}

function outcomeToast(r: ActionDecisionResponse): [string, string, 'ok' | 'warn' | 'bad' | 'info'] {
  const a = r.action;
  const label = actionLabel(a.action_type);
  if (r.idempotent_replay)
    return [
      'Already recorded',
      `The server returned the stored result for this key (${a.approval_status}); no new effect.`,
      'info',
    ];
  if (a.approval_status === 'executed')
    return [`${label} executed (simulated)`, 'Server-confirmed. No external system was changed.', 'ok'];
  if (a.approval_status === 'approved') return [`${label} approved`, 'Server-confirmed.', 'ok'];
  if (a.approval_status === 'rejected')
    return [`${label} rejected`, 'Server-confirmed. Nothing was executed.', 'warn'];
  if (a.approval_status === 'failed')
    return [
      'Simulated execution failed',
      'The approval was recorded but the simulation failed; it will not be retried automatically.',
      'bad',
    ];
  return [label, `Server status: ${a.approval_status}`, 'info'];
}

const MIN_REASON = 5;
const MAX_REASON = 500;

/** Explicit confirmation for one decision. The idempotency key is fixed for the dialog's lifetime. */
export function DecisionDialog({
  action,
  decision,
  ticketId,
  onClose,
}: {
  action: ProposedActionView;
  decision: 'approve' | 'reject';
  ticketId: string;
  onClose: () => void;
}) {
  const toast = useToast();
  const [key] = useState(() => newIdempotencyKey(decision));
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);
  const [attempted, setAttempted] = useState(false);
  const trimmed = reason.trim();
  const reasonOk = trimmed.length >= MIN_REASON && trimmed.length <= MAX_REASON;
  const ambiguous = error !== null && (error.kind === 'network' || error.kind === 'timeout');
  const terminalError = error !== null && !ambiguous && error.status !== 422;

  const refresh = () => {
    queryCache.invalidate(qk.run(action.run_id));
    queryCache.invalidate(qk.actions(action.run_id));
    queryCache.invalidate(qk.audit(action.run_id));
    queryCache.invalidate(qk.ticket(ticketId));
    queryCache.invalidate(qk.ticketsAll);
  };

  const submit = async () => {
    if (!reasonOk || busy) return;
    setBusy(true);
    setAttempted(true);
    setError(null);
    try {
      const res = await decideAction(action.run_id, action.action_id, {
        decision,
        reason: trimmed,
        idempotencyKey: key,
      });
      refresh();
      const [t, b, tone] = outcomeToast(res);
      toast(t, b, tone);
      onClose();
    } catch (e) {
      const err = isApiError(e) ? e : new ApiError('invalid_response', 'Unexpected error.');
      setError(err);
      if (err.kind === 'http') refresh(); // the server state is authoritative: show it
    } finally {
      setBusy(false);
    }
  };

  const approve = decision === 'approve';
  return (
    <Modal
      open
      onClose={busy ? () => {} : onClose}
      title={`${approve ? 'Approve' : 'Reject'}: ${actionLabel(action.action_type).toLowerCase()}?`}
      icon={approve ? 'shieldCheck' : 'x'}
      tone={approve ? 'info' : 'bad'}
      footer={
        <>
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            {terminalError ? 'Close' : 'Cancel'}
          </button>
          {!terminalError && (
            <button
              type="button"
              className={`btn ${approve ? 'primary' : 'danger solid'}${busy ? ' is-loading' : ''}`}
              onClick={submit}
              disabled={!reasonOk || busy}
            >
              <Icon name={busy ? 'loader' : approve ? 'check' : 'x'} className={busy ? 'spin' : ''} />
              {busy
                ? 'Waiting for the server…'
                : ambiguous
                  ? 'Retry with the same key'
                  : approve
                    ? 'Approve and run simulation'
                    : 'Reject action'}
            </button>
          )}
        </>
      }
    >
      <div style={{ display: 'grid', gap: 12 }}>
        <p className="muted">{action.rationale}</p>
        <div className="code-box">
          <div className="cb-head">
            <Icon name="zap" size="xs" />
            <span className="mono">{action.action_type}</span> · simulated · risk {action.risk_level}
          </div>
          <pre>
            {Object.entries(action.parameters).map(([k, v]) => (
              <span key={k}>
                <span className="k">{k}</span>: {typeof v === 'string' ? v : JSON.stringify(v)}
                {'\n'}
              </span>
            ))}
            <span className="k">idempotency_key</span>: {key}
          </pre>
        </div>
        <SimulatedNotice />
        <div className="field">
          <label htmlFor="decision-reason">
            Reason (required, {MIN_REASON}–{MAX_REASON} characters, written to the audit trail)
          </label>
          <textarea
            id="decision-reason"
            className="textarea"
            rows={3}
            style={{ minHeight: 84 }}
            value={reason}
            maxLength={MAX_REASON}
            onChange={(e) => setReason(e.target.value)}
            disabled={busy || terminalError}
            data-autofocus
            aria-invalid={attempted && !reasonOk}
          />
          <span className="caption">
            {trimmed.length}/{MAX_REASON}
            {trimmed.length > 0 && trimmed.length < MIN_REASON ? ` · at least ${MIN_REASON} characters` : ''}
          </span>
        </div>
        {approve ? (
          <div className="callout">
            <Icon name="shield" />
            <div>
              Before anything runs, the server re-checks your demo identity’s role (this action needs{' '}
              {requiredRole(action.risk_level)}), the tenant, the run state, the action allowlist, current
              policy conditions and this idempotency key. The outcome shown afterwards is the server’s.
            </div>
          </div>
        ) : (
          <p className="caption">
            Nothing will run. The rejection and your reason are written to the append-only audit trail.
          </p>
        )}
        {error && (
          <div className={`callout ${ambiguous ? 'warn' : 'bad'}`} role="alert">
            <Icon name={ambiguous ? 'alert' : 'xCircle'} />
            <div>
              {ambiguous ? (
                <>
                  <b>The outcome is unknown.</b> The connection failed before the server answered. Retrying
                  reuses the same idempotency key, so the server applies this decision at most once.
                </>
              ) : (
                <>
                  <b>{error.code ?? `HTTP ${error.status ?? ''}`}</b> — {error.message}
                  {error.status === 409 && ' The current state has been reloaded.'}
                  {error.status === 403 &&
                    error.code !== 'DEMO_READ_ONLY' &&
                    ' Choose a demo identity with the required role (VITE_DEMO_USER) to decide this action.'}
                </>
              )}
              {error.requestId && <div className="caption mono">request {error.requestId}</div>}
            </div>
          </div>
        )}
      </div>
    </Modal>
  );
}
