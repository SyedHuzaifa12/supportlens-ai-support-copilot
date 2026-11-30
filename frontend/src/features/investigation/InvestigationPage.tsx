import { useEffect, useMemo, useState } from 'react';
import { useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { Icon } from '../../components/Icon';
import { Modal } from '../../components/overlays';
import { useToast } from '../../components/toastContext';
import { useIdentity } from '../../hooks/useIdentity';
import {
  Badge,
  Callout,
  Empty,
  ErrorState,
  PriorityBadge,
  Skel,
  SkeletonBlock,
  SpecBadge,
  TicketStatusBadge,
} from '../../components/ui';
import { clearOutcome, startAnalysis, useAnalyses } from '../../hooks/analysisStore';
import { buildLedger } from '../../lib/evidence';
import { durationMs, fmtMs, fmtTime, plural, shortId } from '../../lib/format';
import { isActiveRun, isFailedRun, runStatusBadge } from '../../lib/labels';
import type { AnalysisRunResponse, ProposedActionView, TicketDetail } from '../../types/api';
import { DecisionDialog } from './ActionReview';
import { DiagnosisCard } from './DiagnosisCard';
import { EvidenceContext } from './evidenceContext';
import { EvidenceSide } from './EvidenceSide';
import { CustomerResponse, ResolutionSection } from './ResolutionSection';
import { RunProgress, ZendeskNoteButton } from './RunProgress';
import { deriveStages, isClarification, pendingActions, type Stage } from './runView';
import { SourceInspector } from './SourceInspector';
import { TechnicalDetails, type TechTab } from './TechnicalDetails';
import { TicketCard } from './TicketCard';
import { useActiveRunPolling, useInvestigation, useRecoveryPolling } from './useInvestigation';

function useElapsed(since: number | null): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (since === null) return;
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, [since]);
  return since === null ? 0 : Math.max(0, now - since);
}

function Stages({ stages }: { stages: Stage[] }) {
  const cls: Record<Stage['state'], string> = {
    done: 'done',
    failed: 'failed',
    skipped: 'skipped',
    pending: '',
    unknown: 'skipped',
  };
  const sr: Record<Stage['state'], string> = {
    done: 'done',
    failed: 'failed',
    skipped: 'not reached',
    pending: 'waiting',
    unknown: 'no step record',
  };
  return (
    <ol className="stages" aria-label="Investigation progress">
      {stages.map((s, i) => (
        <li key={s.label} style={{ display: 'contents' }}>
          {i > 0 && (
            <span
              className={`step-link ${stages[i - 1]?.state === 'done' && s.state === 'done' ? 'done' : ''}`}
              aria-hidden="true"
            />
          )}
          <span
            className={`step ${cls[s.state]}`}
            title={s.degraded ? 'Completed in a degraded mode' : undefined}
          >
            <span className="s-ico" aria-hidden="true">
              {s.state === 'done' && <Icon name="check" />}
              {s.state === 'failed' && <Icon name="x" />}
              {(s.state === 'skipped' || s.state === 'unknown') && <Icon name="minus" />}
            </span>
            <span className="s-lbl">
              {s.label}
              {s.degraded ? ' (degraded)' : ''}
            </span>
            <span className="sr-only"> — {sr[s.state]}</span>
          </span>
        </li>
      ))}
    </ol>
  );
}

function Header({
  ticket,
  hasRuns,
  analysing,
  elapsed,
  onAnalyse,
  analyseBlockedReason,
}: {
  ticket: TicketDetail;
  hasRuns: boolean;
  analysing: boolean;
  elapsed: number;
  onAnalyse: () => void;
  /** Set when the server will not let this caller start an analysis (e.g. read-only public demo). */
  analyseBlockedReason: string | null;
}) {
  return (
    <header className="ws-header">
      <div style={{ minWidth: 0 }}>
        <div className="ws-title-row">
          <span className="ws-id">{ticket.ticket_ref}</span>
          <h1 className="ws-title">{ticket.subject}</h1>
        </div>
        <div className="ws-meta">
          <span className="m">
            <Icon name="building" size="sm" />
            {ticket.customer.name}
          </span>
          <span className="m">
            <Icon name="plug" size="sm" />
            {ticket.integration_key ?? 'No integration on ticket'}
          </span>
          <PriorityBadge priority={ticket.priority} />
          <TicketStatusBadge status={ticket.status} />
        </div>
      </div>
      <div className="ws-actions">
        <button
          type="button"
          className={`btn ${hasRuns ? '' : 'primary'}`}
          onClick={onAnalyse}
          disabled={analysing || analyseBlockedReason !== null}
          title={analyseBlockedReason ?? undefined}
        >
          <Icon
            name={analysing ? 'loader' : hasRuns ? 'refresh' : 'play'}
            className={analysing ? 'spin' : ''}
          />
          {analysing
            ? `Analysing… ${Math.round(elapsed / 1000)} s`
            : hasRuns
              ? 'Re-run analysis'
              : 'Run analysis'}
        </button>
      </div>
    </header>
  );
}

function AnalyseDialog({
  rerun,
  ticketRef,
  onConfirm,
  onClose,
}: {
  rerun: boolean;
  ticketRef: string;
  onConfirm: () => void;
  onClose: () => void;
}) {
  return (
    <Modal
      open
      onClose={onClose}
      icon="play"
      title={`${rerun ? 'Re-run' : 'Run'} the analysis for ${ticketRef}?`}
      footer={
        <>
          <button type="button" className="btn" onClick={onClose}>
            Cancel
          </button>
          <button type="button" className="btn primary" onClick={onConfirm} data-autofocus>
            <Icon name="play" />
            Start analysis
          </button>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 10 }}>
        <p className="muted">
          The backend runs the workflow <b>synchronously</b> with its configured LLM provider and returns when
          the run is finished — typically tens of seconds. It uses provider quota.
        </p>
        <Callout icon="shield">
          Nothing is sent to the customer and no action executes. Any proposed action waits for a human
          decision.
          {rerun
            ? ' Re-running always starts a new run (force_refresh); earlier runs stay readable.'
            : ' If an identical completed run already exists, the server returns it instead of starting a new one.'}
        </Callout>
        <p className="caption">
          There is no live progress stream; the workspace shows an elapsed timer until the server answers.
        </p>
      </div>
    </Modal>
  );
}

export default function InvestigationPage() {
  const { ticketId = '' } = useParams();
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const toast = useToast();
  const runParam = params.get('run');
  const { ticket, runs, history, latestId, selectedId, run, audit, isLatest } = useInvestigation(
    ticketId,
    runParam,
  );
  const analyses = useAnalyses();
  const pending = analyses.pending.get(ticketId) ?? null;
  const outcome = analyses.outcomes.get(ticketId) ?? null;
  const elapsed = useElapsed(pending?.startedAt ?? null);
  const [confirmAnalyse, setConfirmAnalyse] = useState(false);
  const [decision, setDecision] = useState<{ action: ProposedActionView; d: 'approve' | 'reject' } | null>(
    null,
  );
  const [sourceId, setSourceId] = useState<string | null>(null);
  const [techOpen, setTechOpen] = useState(false);
  const [techTab, setTechTab] = useState<TechTab>('workflow');

  const ambiguousFailure = Boolean(
    outcome?.error && (outcome.error.kind === 'network' || outcome.error.kind === 'timeout'),
  );
  useActiveRunPolling(ticketId, selectedId, run.data?.status);
  useRecoveryPolling(ticketId, ambiguousFailure);

  const [queuedJob, setQueuedJob] = useState<{ runId: string; jobId: string | null } | null>(null);
  // Surface the server's answer to a finished analysis once, then show that run.
  useEffect(() => {
    if (!outcome) return;
    clearOutcome(ticketId);
    if (outcome.response) {
      const r = outcome.response;
      if (r.reused)
        toast(
          'Existing run returned',
          `The server returned run ${shortId(r.run_id)} instead of starting a new one.`,
          'info',
        );
      else if (r.queued) {
        // customer workspace: the server queued the run (HTTP 202); progress below comes from the worker
        setQueuedJob({ runId: r.run_id, jobId: r.job_id ?? null });
        toast('Analysis queued', 'A worker runs it in the background; progress appears below.', 'info');
      } else if (r.status.startsWith('FAILED')) toast('Analysis failed', r.error?.message ?? r.status, 'bad');
      else toast('Analysis complete', `Run ${shortId(r.run_id)} · ${runStatusBadge(r.status).label}`, 'ok');
      setParams({ run: r.run_id }, { replace: false });
    } else if (outcome.error) {
      const e = outcome.error;
      if (ambiguousFailure)
        toast(
          'Connection lost during analysis',
          'The server may still be running it. Checking the run history…',
          'warn',
        );
      else if (e.code === 'ANALYSIS_IN_PROGRESS')
        toast('Already running', 'An analysis of this ticket is already in progress.', 'warn');
      else toast('Analysis not started', `${e.message}${e.code ? ` (${e.code})` : ''}`, 'bad');
    }
  }, [outcome, ticketId, toast, setParams, ambiguousFailure]);

  const ledger = useMemo(() => (run.data ? buildLedger(run.data) : null), [run.data]);

  const identity = useIdentity();
  const analyseBlockedReason = identity.canAnalyse
    ? null
    : (identity.notice ?? 'Starting an analysis is not available for this session.');
  const onAnalyse = () => {
    if (analyseBlockedReason) {
      toast('Read-only demo', analyseBlockedReason, 'info');
      return;
    }
    setConfirmAnalyse(true);
  };
  const confirm = () => {
    setConfirmAnalyse(false);
    if (!ticket.data) return;
    const p = startAnalysis(ticketId, ticket.data.ticket_ref, history.length > 0);
    if (p === null)
      toast('Already running', 'This ticket already has an analysis in progress in this browser.', 'warn');
  };
  const selectRun = (id: string) => setParams(id === latestId ? {} : { run: id });

  if (ticket.status === 'loading') {
    return (
      <div className="page scroll" aria-busy="true">
        <Skel w="40%" h={22} />
        <div style={{ height: 16 }} />
        <SkeletonBlock lines={4} />
      </div>
    );
  }
  if (ticket.status === 'error' || !ticket.data) {
    return (
      <div className="page scroll">
        <ErrorState error={ticket.error} onRetry={ticket.refetch} what="this ticket" />
        <div style={{ marginTop: 12 }}>
          <button type="button" className="btn sm" onClick={() => navigate('/tickets')}>
            <Icon name="chevL" size="sm" />
            Back to tickets
          </button>
        </div>
      </div>
    );
  }

  const t = ticket.data;
  const r: AnalysisRunResponse | undefined = run.data;
  const analysing = pending !== null;
  const stages = deriveStages(r, analysing && !r);
  const failed = r ? isFailedRun(r.status) : false;
  const pend = pendingActions(r);
  const clar = r ? isClarification(r) : false;
  const verified = Boolean(r?.verification?.passed);

  const statusMeta = analysing ? (
    <>
      <Badge tone="b-run" icon="loader" spin>
        Analysing
      </Badge>
      <span className="num">{Math.round(elapsed / 1000)} s</span>
      <span className="caption hide-narrow">synchronous request · no live step stream</span>
    </>
  ) : r ? (
    <>
      <SpecBadge spec={runStatusBadge(r.status)} />
      <span className="caption">
        {fmtMs(durationMs(r.started_at, r.completed_at))}
        <span className="hide-narrow"> · {fmtTime(r.created_at)} UTC</span>
      </span>
      {/* phones hide the header actions (prototype CSS), so the re-run control lives here too */}
      <button type="button" className="btn sm ghost only-xs" onClick={onAnalyse}>
        <Icon name="refresh" size="sm" />
        Re-run
      </button>
      <button
        type="button"
        className="btn sm ghost"
        onClick={() => {
          setTechOpen(true);
          window.setTimeout(() => document.getElementById('ws-tech')?.scrollIntoView({ block: 'start' }), 30);
        }}
      >
        <Icon name="cpu" size="sm" />
        Technical details
      </button>
    </>
  ) : null;

  return (
    <div className="ws scroll" id="ws">
      <Header
        ticket={t}
        hasRuns={history.length > 0}
        analysing={analysing}
        elapsed={elapsed}
        onAnalyse={onAnalyse}
        analyseBlockedReason={analyseBlockedReason}
      />
      <div className="ws-status">
        {r || analysing ? (
          <Stages stages={stages} />
        ) : (
          <span className="caption">No analysis has been run for this ticket yet.</span>
        )}
        <div className="status-meta">
          {history.length > 1 && (
            <>
              <label className="sr-only" htmlFor="run-sel">
                Analysis run
              </label>
              <select
                className="select"
                id="run-sel"
                value={selectedId ?? ''}
                onChange={(e) => selectRun(e.target.value)}
              >
                {history.map((h, i) => (
                  <option key={h.run_id} value={h.run_id}>
                    {i === 0 ? 'Latest · ' : ''}
                    {fmtTime(h.created_at)} · {runStatusBadge(h.status).label}
                  </option>
                ))}
              </select>
            </>
          )}
          {statusMeta}
        </div>
      </div>
      <div className={`ws-body${r && ledger ? '' : ' no-side'}`}>
        <div className="ws-main scroll">
          <div className="ws-main-inner">
            {analysing && r && (
              <div className="live-row" role="status">
                <Icon name="loader" className="spin" />
                <span className="grow">
                  A new analysis is running ({Math.round(elapsed / 1000)} s). Showing the previously selected
                  run until the server answers.
                </span>
              </div>
            )}
            {ambiguousFailure && (
              <Callout tone="warn">
                <b>The connection dropped before the server answered.</b> The analysis may still complete on
                the server; the run history is being re-checked automatically.
              </Callout>
            )}
            {r && !isLatest && latestId && (
              <div className="callout warn">
                <Icon name="history" />
                <div className="grow">
                  You’re viewing an earlier run ({runStatusBadge(r.status).label}, {fmtTime(r.created_at)}{' '}
                  UTC).
                </div>
                <button type="button" className="btn sm" onClick={() => selectRun(latestId)}>
                  Back to latest run
                </button>
              </div>
            )}
            {r && isActiveRun(r.status) && (
              <Callout icon="loader">
                This run is <b>{r.status}</b> on the server. The workspace re-checks it with back-off until it
                finishes.
                <RunProgress
                  runId={r.run_id}
                  jobId={queuedJob?.runId === r.run_id ? queuedJob.jobId : null}
                />
              </Callout>
            )}
            {pend.length > 0 && (
              <div className="approval-prompt" role="status">
                <Icon name="clock" />
                <div className="grow" style={{ minWidth: 0 }}>
                  <div className="a-title">
                    {pend.length === 1
                      ? 'A simulated action needs a decision'
                      : `${pend.length} simulated actions need a decision`}
                  </div>
                  <div className="a-sub">
                    Nothing runs until it is approved, and the server re-checks every approval.
                  </div>
                </div>
                <button
                  type="button"
                  className="btn sm primary"
                  onClick={() =>
                    document.getElementById(`act-${pend[0]?.action_id}`)?.scrollIntoView({ block: 'center' })
                  }
                >
                  Review
                </button>
              </div>
            )}
            <section className="sec" id="sec-ticket" aria-labelledby="h-ticket">
              <div className="sec-head">
                <h2 className="sec-title" id="h-ticket">
                  Customer request
                </h2>
              </div>
              <TicketCard ticket={t} />
            </section>

            {runs.status === 'error' && (
              <ErrorState error={runs.error} onRetry={runs.refetch} what="the run history" />
            )}
            {runs.status === 'success' && history.length === 0 && !analysing && (
              <Empty
                icon="target"
                title="Not analysed yet"
                action={
                  <button type="button" className="btn primary" onClick={onAnalyse}>
                    <Icon name="play" />
                    Run analysis
                  </button>
                }
              >
                Start an analysis to gather this customer’s evidence, retrieve documentation and draft a
                grounded diagnosis.
              </Empty>
            )}
            {analysing && !r && (
              <div className="diag-pending">
                <Icon name="target" size="lg" />
                <div className="grow">
                  <div style={{ font: 'var(--t-label)', color: 'var(--text)' }}>Analysis in progress</div>
                  <div>
                    The server is running the workflow ({Math.round(elapsed / 1000)} s). The diagnosis,
                    evidence and any proposed actions appear when it returns.
                  </div>
                </div>
              </div>
            )}
            {selectedId && run.status === 'loading' && <SkeletonBlock lines={4} />}
            {selectedId && run.status === 'error' && (
              <ErrorState error={run.error} onRetry={run.refetch} what="this run" />
            )}

            {r && ledger && (
              <EvidenceContext.Provider
                value={{ run: r, ledger, selectedId: sourceId, openSource: setSourceId }}
              >
                <section className="sec" id="sec-diagnosis" aria-labelledby="h-diag">
                  <div className="sec-head">
                    <h2 className="sec-title" id="h-diag">
                      AI diagnosis
                    </h2>
                  </div>
                  <DiagnosisCard run={r} onRerun={onAnalyse} canRerun={!analysing} />
                </section>
                <section className="sec" id="sec-resolution" aria-labelledby="h-res">
                  <div className="sec-head">
                    <h2 className="sec-title" id="h-res">
                      {clar ? 'Information to request' : 'Recommended resolution'}
                    </h2>
                  </div>
                  <ResolutionSection
                    run={r}
                    isLatest={isLatest}
                    onDecide={(action, d) => setDecision({ action, d })}
                    onRerun={onAnalyse}
                    canRerun={!analysing}
                  />
                </section>
                {r.status === 'COMPLETED_AWAITING_REVIEW' && isLatest && (
                  <ZendeskNoteButton runId={r.run_id} source={t.source} />
                )}
                <CustomerResponse run={r} clarification={clar} />
                <SourceInspector
                  evidenceId={sourceId}
                  onClose={() => setSourceId(null)}
                  onOpen={setSourceId}
                />
              </EvidenceContext.Provider>
            )}
          </div>
          {r && ledger && (
            <div className="ws-tech-wrap">
              <EvidenceContext.Provider
                value={{ run: r, ledger, selectedId: sourceId, openSource: setSourceId }}
              >
                <TechnicalDetails
                  run={r}
                  history={history}
                  audit={audit}
                  selectedId={selectedId}
                  onSelectRun={selectRun}
                  open={techOpen}
                  onToggle={() => setTechOpen((o) => !o)}
                  tab={techTab}
                  onTab={setTechTab}
                />
              </EvidenceContext.Provider>
            </div>
          )}
          {!r && <div style={{ height: 40 }} />}
        </div>
        {r && ledger && (
          <aside className="ws-side scroll" aria-label="Evidence">
            <EvidenceContext.Provider
              value={{ run: r, ledger, selectedId: sourceId, openSource: setSourceId }}
            >
              <EvidenceSide verified={verified} failed={failed} />
            </EvidenceContext.Provider>
          </aside>
        )}
      </div>
      {pend.length > 0 && (
        <div className="mobile-actionbar">
          <span style={{ color: 'var(--accent)' }}>
            <Icon name="clock" />
          </span>
          <span className="grow" style={{ font: 'var(--t-label)' }}>
            {plural(pend.length, 'action')} awaiting a decision
          </span>
          <button
            type="button"
            className="btn sm primary"
            onClick={() =>
              document.getElementById(`act-${pend[0]?.action_id}`)?.scrollIntoView({ block: 'center' })
            }
          >
            Review
          </button>
        </div>
      )}
      {confirmAnalyse && (
        <AnalyseDialog
          rerun={history.length > 0}
          ticketRef={t.ticket_ref}
          onConfirm={confirm}
          onClose={() => setConfirmAnalyse(false)}
        />
      )}
      {decision && (
        <DecisionDialog
          action={decision.action}
          decision={decision.d}
          ticketId={ticketId}
          onClose={() => setDecision(null)}
        />
      )}
    </div>
  );
}
