import { useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { JourneyDiagram } from '../../components/flow/JourneyDiagram';
import { Icon } from '../../components/Icon';
import { Badge, ErrorState, KV, SkeletonBlock, SpecBadge } from '../../components/ui';
import type { ApiQuery } from '../../hooks/useApiQuery';
import { allCitedIds } from '../../lib/evidence';
import { durationMs, fmtMs, fmtN, fmtScore, fmtTime, plural, shortId } from '../../lib/format';
import { EVIDENCE_TYPE_LABEL, auditLabel, auditTone, nodeInfo, runStatusBadge } from '../../lib/labels';
import type {
  AnalysisRunResponse,
  AnalysisRunSummary,
  AuditTrailResponse,
  NodeTiming,
  ToolCallTrace,
} from '../../types/api';
import { Cite } from './Citations';
import { useEvidence } from './evidenceContext';
import { journeyView, optionalAgents } from './runView';

type Tab = 'workflow' | 'evidence' | 'retrieval' | 'run';
const TABS: [Tab, string][] = [
  ['workflow', 'Workflow'],
  ['evidence', 'Customer evidence'],
  ['retrieval', 'Retrieval'],
  ['run', 'Run'],
];

function Block({ title, sub, children }: { title: string; sub?: string; children: ReactNode }) {
  return (
    <div className="tech-block">
      <div className="pane-head">
        <span className="pane-title">{title}</span>
        {sub && <span className="pane-sub">{sub}</span>}
      </div>
      <div className="pane-body">{children}</div>
    </div>
  );
}

function ConfigLine({ run }: { run: AnalysisRunResponse }) {
  const o = optionalAgents(run);
  if (!o.traced) {
    return (
      <div className="tech-note">
        <Icon name="info" size="xs" />
        <span>
          No agentic trace on this run: it used the <b>deterministic</b> graph (fixed edges, no Supervisor
          call). The Evidence Agent, Knowledge Agent and Critic did not run.
        </span>
      </div>
    );
  }
  const on = (b: boolean) => (b ? 'ran' : 'did not run');
  return (
    <div className="tech-note">
      <Icon name="info" size="xs" />
      <span>
        Orchestration: <b>{o.mode}</b>
        {o.mode === 'deterministic'
          ? ' (fixed edges, no Supervisor call)'
          : ` · ${plural(o.supervisorDecisions.length, 'routing decision')}`}
        . Evidence Agent {on(o.evidenceAgent)} · Knowledge Agent {on(o.knowledgeAgent)} · Critic{' '}
        {on(o.critic)}.
      </span>
    </div>
  );
}

function NodeDetail({ run, node }: { run: AnalysisRunResponse; node: string }) {
  const c = run.classification;
  const errs = run.errors.filter((e) => e.node === node);
  const body: ReactNode = (() => {
    switch (node) {
      case 'validate_and_classify':
        return c ? (
          <KV
            rows={[
              ['Category', <span className="mono">{c.issue_category}</span>],
              ['Integration', <span className="mono">{c.integration_key ?? '—'}</span>],
              ['Search queries', c.search_queries.length ? c.search_queries.join(' · ') : '—'],
              ['Required context', c.required_context.join(', ') || '—'],
              ['Ambiguity flags', c.ambiguity_flags.join(', ') || 'None'],
            ]}
          />
        ) : null;
      case 'fetch_customer_context': {
        const s = run.context_summary;
        return s ? (
          <KV
            rows={[
              ['Connector status', s.connector_status ?? '—'],
              ['Sync events', String(s.sync_events_found)],
              ['App logs', String(s.application_logs_found)],
              ['Related tickets', String(s.related_tickets_found)],
              ['Release events', String(s.release_events_found)],
              ['Missing', s.missing_data.join(', ') || 'Nothing reported missing'],
            ]}
          />
        ) : null;
      }
      case 'retrieve_knowledge': {
        const r = run.retrieval;
        return r ? (
          <KV
            rows={[
              ['Queries run', String(r.queries_run)],
              ['Candidates → final', `${r.candidate_chunks} → ${r.final_chunks}`],
              [
                'Modes',
                `${r.retrieval_modes.join(', ') || '—'} · rerank ${r.reranker_modes.join(', ') || '—'}`,
              ],
              ['Degraded', r.degraded.join(', ') || 'No'],
            ]}
          />
        ) : null;
      }
      case 'diagnose_issue':
        return run.diagnosis ? (
          <KV
            rows={[
              ['Status', <span className="mono">{run.diagnosis.status}</span>],
              ['Confidence', `${run.diagnosis.overall_confidence} (model label)`],
              [
                'Facts · hypotheses',
                `${run.diagnosis.confirmed_facts.length} · ${run.diagnosis.hypotheses.length}`,
              ],
            ]}
          />
        ) : null;
      case 'draft_resolution':
      case 'draft_clarification':
        return run.resolution ? (
          <KV
            rows={[
              ['Steps', String(run.resolution.troubleshooting_steps.length)],
              ['Escalation', run.resolution.escalation_required ? 'Recommended' : 'Not recommended'],
              ['Proposal drafted', run.resolution.proposed_action?.action_type ?? 'None'],
            ]}
          />
        ) : null;
      case 'verify_evidence_references':
        return run.verification ? (
          <div className="checks">
            <span className={`check ${run.verification.passed ? 'ok' : 'no'}`}>
              <Icon name={run.verification.passed ? 'check' : 'x'} />
              {run.verification.checked_evidence_ids} cited ids checked ·{' '}
              {run.verification.passed ? 'passed' : 'failed'}
            </span>
            {run.verification.passed_checks.map((p) => (
              <span key={p} className="check ok">
                <Icon name="check" />
                {p}
              </span>
            ))}
            <span className="check ok">
              <Icon name="shieldCheck" />
              Disposition: {run.verification.disposition ?? 'not recorded'}
            </span>
          </div>
        ) : null;
      default:
        return null;
    }
  })();
  return (
    <>
      {body ?? <div className="caption">No further detail is returned for this step.</div>}
      {errs.map((e, i) => (
        <div key={i} className="callout bad">
          <Icon name="xCircle" />
          <div>
            <b className="mono">{e.code}</b> — {e.message} {e.retryable ? '(retryable)' : ''}
          </div>
        </div>
      ))}
    </>
  );
}

function Timeline({ run }: { run: AnalysisRunResponse }) {
  const [open, setOpen] = useState<Set<string>>(new Set());
  const nodes: NodeTiming[] = run.diagnostics?.nodes ?? [];
  const decisions = optionalAgents(run).supervisorDecisions;
  const toggle = (k: string) =>
    setOpen((s) => {
      const n = new Set(s);
      if (n.has(k)) n.delete(k);
      else n.add(k);
      return n;
    });
  if (!nodes.length) {
    return (
      <div className="pane-body caption">
        This run has no persisted step timings (it failed before a result document was saved).
      </div>
    );
  }
  return (
    <ol className="trace-list">
      {decisions.map((d) => (
        <li key={`sv${d.step}`} className="tev route">
          <div className="t-time">S{d.step}</div>
          <div className="t-rail">
            <span className="t-dot" />
          </div>
          <div className="t-body">
            <div className="route-line">
              <span className="who">{d.decision_source === 'llm' ? 'Supervisor (LLM)' : 'Policy'}</span>
              <span className="arrow">→</span>
              <span className="to">{d.accepted}</span>
              <q>
                {d.decision_source === 'policy_forced'
                  ? 'only one eligible worker — no model call'
                  : d.decision_source === 'policy_default'
                    ? `policy default${d.rejection_code ? ` (proposal rejected: ${d.rejection_code})` : ''}`
                    : `chosen from ${d.eligible.join(', ')}`}
              </q>
            </div>
          </div>
        </li>
      ))}
      {nodes.map((n, i) => {
        const info = nodeInfo(n.node);
        const key = `${n.node}-${i}`;
        const isOpen = open.has(key);
        const st = n.status === 'failed' ? 'failed' : n.status === 'skipped' ? 'skipped' : 'done';
        return (
          <li key={key} className="tev">
            <div className="t-time">#{i + 1}</div>
            <div className="t-rail">
              <span className="t-dot" style={st === 'done' ? { color: 'var(--success)' } : undefined}>
                <Icon
                  name={
                    info.kind === 'det'
                      ? 'shield'
                      : st === 'failed'
                        ? 'x'
                        : st === 'skipped'
                          ? 'minus'
                          : 'check'
                  }
                />
              </span>
            </div>
            <div className="t-body">
              <div
                className={`wk ${info.kind === 'det' ? 'det' : info.kind === 'opt' ? 'opt' : ''} st-${st}`}
              >
                <div className="wk-head">
                  <span className="mono-g">{info.mono}</span>
                  <span className="grow" style={{ minWidth: 0 }}>
                    <span className="wk-name">{info.name}</span>{' '}
                    <span className="wk-type">
                      {info.kind === 'llm'
                        ? 'LLM worker'
                        : info.kind === 'opt'
                          ? 'Optional component'
                          : 'Deterministic code'}{' '}
                      · <span className="mono">{n.node}</span>
                    </span>
                  </span>
                  <span className="wk-meta">
                    <span>{fmtMs(n.duration_ms)}</span>
                    {n.status === 'failed' ? (
                      <Badge tone="b-bad" icon="xCircle">
                        Failed
                      </Badge>
                    ) : n.status === 'degraded' ? (
                      <Badge tone="b-warn" icon="alert">
                        Degraded
                      </Badge>
                    ) : n.status === 'skipped' ? (
                      <Badge tone="b-steel" icon="minus">
                        Skipped
                      </Badge>
                    ) : (
                      <Badge tone="b-ok" icon="check">
                        Done
                      </Badge>
                    )}
                  </span>
                  <button
                    type="button"
                    className="icon-btn sm"
                    aria-expanded={isOpen}
                    aria-label={`${isOpen ? 'Hide' : 'Show'} ${info.name} details`}
                    onClick={() => toggle(key)}
                  >
                    <Icon name="chevR" size="sm" className="chev" />
                  </button>
                </div>
                {isOpen && (
                  <div className="wk-detail">
                    <NodeDetail run={run} node={n.node} />
                  </div>
                )}
              </div>
            </div>
          </li>
        );
      })}
    </ol>
  );
}

function LlmUsage({ run }: { run: AnalysisRunResponse }) {
  const d = run.diagnostics;
  if (!d) return <div className="caption">No model usage recorded for this run.</div>;
  const l = d.llm;
  return (
    <KV
      rows={[
        [
          'Provider · model',
          <>
            {d.model_provider} · <span className="mono">{d.model_name ?? 'not recorded'}</span>
          </>,
        ],
        ['Structured output', d.structured_output_mode ?? '—'],
        ['LLM calls', `${l.calls} (repairs ${l.repairs}, provider retries ${l.retries})`],
        ['Tokens', `${fmtN(l.input_tokens)} in · ${fmtN(l.output_tokens)} out`],
        ['Model latency (sum)', fmtMs(l.total_latency_ms)],
        ['Workflow time (sum of steps)', fmtMs(d.total_duration_ms)],
        [
          'Provider fallback',
          d.fallback_provider
            ? `${(l.fallback_calls ?? 0) > 0 ? `used ${plural(l.fallback_calls ?? 0, 'time')}` : 'configured, not used'} (${d.fallback_provider}${d.fallback_model ? ` · ${d.fallback_model}` : ''})${(l.fallback_reasons ?? []).length ? ` — ${(l.fallback_reasons ?? []).join(', ')}` : ''}`
            : 'none configured',
        ],
        ['Providers used', (l.providers_used ?? []).join(', ') || '—'],
        [
          'Prompt versions',
          <span className="mono" style={{ fontSize: 11 }}>
            {Object.values(d.prompt_versions).join(' · ') || '—'}
          </span>,
        ],
      ]}
    />
  );
}

function ToolCalls({ calls }: { calls: ToolCallTrace[] }) {
  const blocked = calls.filter((c) => c.status === 'BLOCKED').length;
  const failed = calls.filter((c) => c.status === 'FAILED').length;
  const rounds = new Map<number, ToolCallTrace[]>();
  calls.forEach((c) => rounds.set(c.round_index, [...(rounds.get(c.round_index) ?? []), c]));
  const tone: Record<string, ['b-ok' | 'b-bad' | 'b-steel', 'check' | 'ban' | 'xCircle' | 'minus']> = {
    SUCCEEDED: ['b-ok', 'check'],
    BLOCKED: ['b-bad', 'ban'],
    FAILED: ['b-bad', 'xCircle'],
    SKIPPED: ['b-steel', 'minus'],
  };
  return (
    <div className="tools-pane">
      <div className="tc-counters">
        <div className="counter">
          <span className="c-label">Tool calls</span>
          <span className="c-val num">{calls.length}</span>
        </div>
        <div className="counter">
          <span className="c-label">Rounds</span>
          <span className="c-val num">{rounds.size}</span>
        </div>
        <div className="counter">
          <span className="c-label">Blocked · failed</span>
          <span className="c-val num" style={blocked + failed ? { color: 'var(--danger)' } : undefined}>
            {blocked} · {failed}
          </span>
        </div>
      </div>
      {[...rounds.entries()].map(([r, cs]) => (
        <div key={r}>
          <div className="round-head">
            <Icon name="layers" size="sm" />
            {r === 0 ? 'Deterministic floor / fallback' : `Model round ${r}`}
            <span className="rh-plan">{plural(cs.length, 'call')}</span>
          </div>
          {cs.map((c) => {
            const [t, ic] = tone[c.status] ?? ['b-steel', 'minus'];
            return (
              <div
                key={c.call_id}
                className={`tc ${c.status === 'BLOCKED' ? 'blocked' : c.status === 'FAILED' ? 'failed' : ''}`}
              >
                <div
                  className="tc-row"
                  style={{ gridTemplateColumns: '34px minmax(0,1fr) auto 64px minmax(0,max-content)' }}
                >
                  <span className="tc-idx mono">{c.call_id.slice(0, 6)}</span>
                  <span style={{ minWidth: 0 }}>
                    <span className="tool-name">{c.tool_name}</span>
                    <div className="tc-purpose">
                      {c.execution_mode.replace(/_/g, ' ')}
                      {c.clamped ? ' · arguments clamped' : ''}
                      {c.result_count !== null && c.result_count !== undefined
                        ? ` · ${plural(c.result_count, 'result')}`
                        : ''}
                    </div>
                  </span>
                  <Badge tone={t} icon={ic}>
                    {c.status.toLowerCase()}
                  </Badge>
                  <span className="tc-dur">{fmtMs(c.duration_ms)}</span>
                  <span className="tc-ev">
                    {c.evidence_ids.length ? (
                      c.evidence_ids.map((id) => <Cite key={id} id={id} />)
                    ) : (
                      <span className="caption">no evidence</span>
                    )}
                  </span>
                </div>
                {(c.reason_code || c.rejected_argument_names.length > 0) && (
                  <div className="tc-reason">
                    <Icon name="ban" size="sm" />
                    <span>
                      {c.reason_code ?? ''}
                      {c.rejected_argument_names.length
                        ? ` · rejected arguments: ${c.rejected_argument_names.join(', ')}`
                        : ''}
                    </span>
                  </div>
                )}
                {Object.keys(c.arguments_summary).length > 0 && (
                  <div className="tc-detail" style={{ gridTemplateColumns: 'minmax(0,1fr)' }}>
                    <div className="code-box">
                      <div className="cb-head">
                        <Icon name="shieldCheck" size="xs" />
                        Validated arguments (tenant and customer are injected by the server, not shown)
                      </div>
                      <pre>
                        {Object.entries(c.arguments_summary).map(([k, v]) => (
                          <span key={k}>
                            <span className="k">{k}</span>: {JSON.stringify(v)}
                            {'\n'}
                          </span>
                        ))}
                      </pre>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

function CustomerEvidenceTab({ run }: { run: AnalysisRunResponse }) {
  const { ledger, openSource } = useEvidence();
  const o = optionalAgents(run);
  const s = run.context_summary;
  return (
    <>
      {o.evidenceAgent ? (
        <>
          <div className="tech-note">
            <Icon name="info" size="xs" />
            The optional Evidence Agent ran in this run. Only the calls returned by the server are listed.
          </div>
          {o.toolCalls.length ? (
            <ToolCalls calls={o.toolCalls} />
          ) : (
            <div className="caption">The trace lists no tool calls.</div>
          )}
          {run.agentic?.evidence_agent && (
            <Block title="Evidence Agent summary" sub={run.agentic.evidence_agent.tool_calling_mode}>
              <KV
                rows={[
                  ['Mode used', run.agentic.evidence_agent.mode_used],
                  ['Stop reason', run.agentic.evidence_agent.stop_reason],
                  ['Requests', String(run.agentic.evidence_agent.requests_used)],
                  ['Scope-override attempts', String(run.agentic.evidence_agent.scope_override_attempts)],
                  ['Sufficiency', run.agentic.evidence_agent.sufficiency],
                ]}
              />
            </Block>
          )}
        </>
      ) : (
        <div className="callout">
          <Icon name="info" />
          <div>
            <b>Evidence Agent: did not run.</b> No LLM chose a tool in this run. Customer evidence was
            assembled by deterministic, tenant-scoped code and masked before use.{' '}
            <Link to="/architecture">How the optional Evidence Agent works</Link>
          </div>
        </div>
      )}
      <div className="tech-block">
        <div className="pane-head">
          <span className="pane-title">Customer evidence in the ledger</span>
          <span className="pane-sub">{plural(ledger.customer.length, 'item')}</span>
        </div>
        {ledger.customer.length ? (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Kind</th>
                  <th>Source</th>
                  <th className="hide-sm">Occurred (UTC)</th>
                </tr>
              </thead>
              <tbody>
                {ledger.customer.map((i) => (
                  <tr key={i.id} className="clickable" onClick={() => openSource(i.id)}>
                    <td>
                      <Cite id={i.id} />
                    </td>
                    <td style={{ whiteSpace: 'nowrap' }}>
                      {i.kind === 'customer'
                        ? (EVIDENCE_TYPE_LABEL[i.ref.evidence_type] ?? i.ref.evidence_type)
                        : ''}
                    </td>
                    <td>
                      <span className="ellipsis" style={{ display: 'block', maxWidth: 380 }}>
                        {i.kind === 'customer' ? i.ref.source_label : ''}
                      </span>
                    </td>
                    <td className="hide-sm num" style={{ whiteSpace: 'nowrap' }}>
                      {i.kind === 'customer' && i.ref.occurred_at
                        ? fmtTime(i.ref.occurred_at, { sec: true })
                        : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="pane-body caption">No customer evidence was returned for this run.</div>
        )}
      </div>
      {s && (
        <Block title="What was looked up" sub="context summary — counts only, no causal claims">
          <KV
            rows={[
              ['Customer', `${s.customer_ref ?? '—'} · ${s.plan ?? '—'} plan · v${s.product_version ?? '—'}`],
              ['Integration · connector', `${s.integration_key ?? '—'} · ${s.connector_status ?? '—'}`],
              [
                'Found',
                `${s.sync_events_found} sync events · ${s.application_logs_found} logs · ${s.related_tickets_found} related tickets · ${s.release_events_found} release events`,
              ],
              ['Missing', s.missing_data.join(', ') || 'Nothing reported missing'],
              ['Cooldown ends', s.cooldown_ends_at ? `${fmtTime(s.cooldown_ends_at)} UTC` : '—'],
            ]}
          />
        </Block>
      )}
      <div className="row wrap" style={{ gap: 6 }}>
        <span className="scope-chip">
          <Icon name="lock" size="xs" />
          scope derived by the server
        </span>
        <span className="scope-chip">
          <Icon name="eye" size="xs" />
          read-only
        </span>
        <span className="scope-chip">
          <Icon name="eyeOff" size="xs" />
          masked
        </span>
      </div>
    </>
  );
}

function RetrievalTab({ run }: { run: AnalysisRunResponse }) {
  const r = run.retrieval;
  const { ledger } = useEvidence();
  const cited = new Set(allCitedIds(run));
  const k = run.agentic?.knowledge;
  if (!r) return <div className="empty">No retrieval record was saved for this run.</div>;
  return (
    <div className="retr">
      <div className="query-block">
        <div className="q-line">
          <span className="ql">Queries</span>
          <span>
            {r.queries_run} run · query text is not returned by the API{' '}
            {run.classification?.search_queries.length ? (
              <span className="caption">
                (triage proposed: {run.classification.search_queries.join(' · ')})
              </span>
            ) : null}
          </span>
        </div>
        <div className="q-line">
          <span className="ql">Rewrite</span>
          <span className="caption">
            {k
              ? k.retry_performed
                ? `Knowledge Agent retried once (${k.criteria.join(', ') || 'weak'}); added ${k.retry_added_source_ids.length} source(s).`
                : `Knowledge Agent assessed the first pass${k.weak ? ' as weak but did not retry' : ' as not weak'}; no retry.`
              : 'None — no Knowledge Agent trace on this run (one deterministic pass).'}
          </span>
        </div>
      </div>
      <div className="pipeline" aria-label="Retrieval pipeline">
        <span className="pipe-step">
          <b>Eligibility filter</b>
          <span>
            as of {r.filters.as_of ? fmtTime(r.filters.as_of, { year: true }) : '—'} ·{' '}
            {r.filters.integration_key ?? 'any integration'} · v{r.filters.product_version ?? 'any'}
          </span>
        </span>
        <span className="pipe-arrow">
          <Icon name="arrowR" size="xs" />
        </span>
        <span className="pipe-step">
          <b>{r.retrieval_modes.join(' + ') || 'retrieval'}</b>
          <span>{r.candidate_chunks} candidates</span>
        </span>
        <span className="pipe-arrow">
          <Icon name="arrowR" size="xs" />
        </span>
        <span className="pipe-step">
          <b>Rerank</b>
          <span>{r.reranker_modes.join(', ') || '—'}</span>
        </span>
        <span className="pipe-arrow">
          <Icon name="arrowR" size="xs" />
        </span>
        <span className="pipe-step" style={{ borderColor: 'var(--accent-line)' }}>
          <b>Context</b>
          <span>{r.final_chunks} chunks</span>
        </span>
      </div>
      <div className="filter-line">
        <Icon name="cpu" size="xs" />
        <span className="mono">{r.embedding_model ?? '—'}</span>·
        <span className="mono">{r.reranker_model ?? '—'}</span>· {fmtMs(r.latency_ms)}
        {r.degraded.length > 0 && (
          <Badge tone="b-warn" icon="alert">
            degraded: {r.degraded.join(', ')}
          </Badge>
        )}
      </div>
      {ledger.knowledge.length ? (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th className="num">#</th>
                <th>Source · section</th>
                <th className="hide-sm">Dense · BM25 rank</th>
                <th className="num hide-sm">RRF score</th>
                <th>Rerank</th>
                <th>Cited</th>
              </tr>
            </thead>
            <tbody>
              {ledger.knowledge.map((i) =>
                i.kind !== 'knowledge' ? null : (
                  <tr key={i.id}>
                    <td className="num faint">{i.ref.final_rank}</td>
                    <td>
                      <div className="doc-cell">
                        <b title={i.ref.document_title}>{i.ref.document_title}</b>
                        <span>
                          {i.ref.section_path ?? '—'} · {i.ref.source_id}
                          {i.ref.product_version ? ` · v${i.ref.product_version}` : ''}
                        </span>
                      </div>
                    </td>
                    <td className="hide-sm">
                      <span className="rank-pair">
                        <span className="rank-cell" title="Dense (pgvector) rank">
                          D {i.ref.dense_rank ? `#${i.ref.dense_rank}` : '—'}
                        </span>
                        <span className="rank-cell" title="BM25 rank">
                          B {i.ref.bm25_rank ? `#${i.ref.bm25_rank}` : '—'}
                        </span>
                      </span>
                    </td>
                    <td className="num hide-sm">
                      <span className="mono" style={{ fontSize: 11 }}>
                        {fmtScore(i.ref.rrf_score, 4)}
                      </span>
                    </td>
                    <td>
                      <span className="rank-cell">{fmtScore(i.ref.rerank_score ?? i.ref.score)}</span>
                    </td>
                    <td>
                      {cited.has(i.id) ? <Cite id={i.id} /> : <span className="caption">in context</span>}
                    </td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="pane-body caption">No knowledge chunk was returned for this run.</div>
      )}
      <div className="filter-line">
        <Icon name="info" size="xs" />
        Only the final chunks are returned. Candidates below the cut, the rerank threshold and excluded
        (superseded, future-dated or other-tenant) documents are not exposed by the API.
      </div>
    </div>
  );
}

function AuditList({ audit }: { audit: ApiQuery<AuditTrailResponse> }) {
  if (audit.status === 'loading') return <SkeletonBlock lines={2} />;
  if (audit.status === 'error')
    return <ErrorState compact error={audit.error} onRetry={audit.refetch} what="the audit trail" />;
  const events = audit.data?.events ?? [];
  if (!events.length)
    return (
      <div className="caption">
        No audit events recorded for this run (runs are audited when actions are proposed or decided).
      </div>
    );
  return (
    <div>
      {events.map((e) => {
        const t = auditTone(e.event_type);
        return (
          <div key={e.event_id} className="feed-item">
            <span style={{ color: t.color, marginTop: 1 }}>
              <Icon name={t.icon} size="sm" />
            </span>
            <div className="fi-body">
              <b>{auditLabel(e.event_type)}</b> <span className="mono caption">{e.event_type}</span>
              <div className="caption">
                {e.actor_user_id ? `user ${shortId(e.actor_user_id)}` : 'system'}
                {e.action_id ? ` · action ${shortId(e.action_id)}` : ''}
              </div>
            </div>
            <span className="fi-time">{fmtTime(e.created_at, { sec: true })}</span>
          </div>
        );
      })}
    </div>
  );
}

function RunTab({
  run,
  history,
  audit,
  selectedId,
  onSelectRun,
}: {
  run: AnalysisRunResponse;
  history: AnalysisRunSummary[];
  audit: ApiQuery<AuditTrailResponse>;
  selectedId: string | null;
  onSelectRun: (id: string) => void;
}) {
  const [json, setJson] = useState(false);
  const v = run.verification;
  const o = optionalAgents(run);
  return (
    <>
      <Block title="Run metadata">
        <KV
          rows={[
            ['Run ID', <span className="mono">{run.run_id}</span>],
            ['Status', <SpecBadge spec={runStatusBadge(run.status)} />],
            ['Created', `${fmtTime(run.created_at, { sec: true, year: true })} UTC`],
            [
              'Started → completed',
              `${fmtTime(run.started_at, { sec: true })} → ${fmtTime(run.completed_at, { sec: true })} UTC`,
            ],
            ['Wall-clock duration', fmtMs(durationMs(run.started_at, run.completed_at))],
            ['Tenant scope', 'Derived by the server from the demo identity; not returned to the browser'],
            ['Execution', 'Synchronous request (POST /analyse returns when the run is terminal)'],
            [
              'Agentic trace',
              o.traced
                ? `present · ${run.agentic?.orchestration_key ?? ''}`
                : 'absent (all optional agents off)',
            ],
            [
              'Run tokens (agentic)',
              o.traced
                ? `${fmtN(run.agentic?.run_tokens_used)} used · budget ${run.agentic?.run_token_budget ? fmtN(run.agentic.run_token_budget) : 'none'}`
                : '—',
            ],
          ]}
        />
      </Block>
      <Block title="Model usage" sub="as recorded in diagnostics">
        <LlmUsage run={run} />
      </Block>
      <Block title="Verification" sub="deterministic grounding verifier">
        {v ? (
          <div className="checks">
            <span className={`check ${v.passed ? 'ok' : 'no'}`}>
              <Icon name={v.passed ? 'check' : 'x'} />
              {v.checked_evidence_ids} cited evidence ids checked against this run’s registry
            </span>
            {v.checked_records + v.checked_citations > 0 && (
              <span className="check ok">
                <Icon name="check" />
                Re-read from the database: {v.checked_records} records, {v.checked_citations} documentation
                chunks
              </span>
            )}
            {v.passed_checks.map((p) => (
              <span key={p} className="check ok">
                <Icon name="check" />
                {p}
              </span>
            ))}
            {v.issues.map((i, n) => (
              <span key={n} className="check no">
                <Icon name="alert" />
                {i.code}: {i.message}
              </span>
            ))}
            {v.policy_adjustments.map((p, n) => (
              <span key={`p${n}`} className="check no">
                <Icon name="alert" />
                {p}
              </span>
            ))}
            <span className="check ok">
              <Icon name="shieldCheck" />
              Disposition: {v.disposition ?? 'not recorded'}
              {v.checks_version ? ` · checks ${v.checks_version}` : ''}
            </span>
            <span className="caption">
              Structural checks (provenance, tenant visibility, eligibility, rules) — not a semantic
              entailment proof.
            </span>
          </div>
        ) : (
          <div className="caption">Not verified — the run failed before the grounding verifier.</div>
        )}
      </Block>
      {(run.error || run.errors.length > 0 || o.fallbackUsed) && (
        <Block title="Errors and fallback">
          <div style={{ display: 'grid', gap: 8 }}>
            {run.error && (
              <div className="callout bad">
                <Icon name="xCircle" />
                <div>
                  <b className="mono">{run.error.code}</b> — {run.error.message}{' '}
                  {run.error.retryable ? '(retryable)' : '(not retryable)'}
                </div>
              </div>
            )}
            {run.errors.map((e, i) => (
              <div key={i} className="callout warn">
                <Icon name="alert" />
                <div>
                  <b className="mono">{e.code}</b> at <span className="mono">{e.node}</span> — {e.message}
                </div>
              </div>
            ))}
            {o.fallbackUsed && (
              <div className="callout warn">
                <Icon name="shuffle" />
                <div>
                  <b>fallback_used = true.</b> An optional agentic component fell back to the deterministic
                  path
                  {o.fallbackEvents.length
                    ? `: ${o.fallbackEvents.map((f) => `${f.component} (${f.reason_code})`).join(', ')}`
                    : ''}
                  .
                </div>
              </div>
            )}
          </div>
        </Block>
      )}
      <Block title="Audit trail for this run" sub="GET /api/v1/runs/{id}/audit · append-only">
        <AuditList audit={audit} />
      </Block>
      <Block title="Run history" sub={`${plural(history.length, 'run')} for this ticket (newest first)`}>
        <div style={{ display: 'grid', gap: 6 }}>
          {history.map((h) => {
            const cur = h.run_id === selectedId;
            return (
              <button
                key={h.run_id}
                type="button"
                className="related-row"
                aria-current={cur ? 'true' : undefined}
                style={cur ? { borderColor: 'var(--accent-line)' } : undefined}
                onClick={() => onSelectRun(h.run_id)}
              >
                <span className="mono" style={{ fontSize: 11.5 }}>
                  {shortId(h.run_id)}
                </span>
                <span className="grow caption">
                  {fmtTime(h.created_at)} UTC · {fmtMs(durationMs(h.started_at, h.completed_at))}
                </span>
                <SpecBadge spec={runStatusBadge(h.status)} />
              </button>
            );
          })}
        </div>
      </Block>
      <div>
        <button
          type="button"
          className="disclosure-btn"
          aria-expanded={json}
          onClick={() => setJson((j) => !j)}
        >
          <Icon name="chevR" size="sm" className="chev" />
          Run record (the API response, as received)
        </button>
        {json && (
          <>
            <div className="code-box scroll" style={{ marginTop: 8, maxHeight: 320 }}>
              <pre className="json" style={{ padding: 10 }}>
                {JSON.stringify(run, null, 2)}
              </pre>
            </div>
            <div className="caption" style={{ marginTop: 6 }}>
              Excerpts are masked by the server. Secrets, raw tool payloads and prompts are never part of this
              record.
            </div>
          </>
        )}
      </div>
    </>
  );
}

export function TechnicalDetails({
  run,
  history,
  audit,
  selectedId,
  onSelectRun,
  open,
  onToggle,
  tab,
  onTab,
}: {
  run: AnalysisRunResponse;
  history: AnalysisRunSummary[];
  audit: ApiQuery<AuditTrailResponse>;
  selectedId: string | null;
  onSelectRun: (id: string) => void;
  open: boolean;
  onToggle: () => void;
  tab: Tab;
  onTab: (t: Tab) => void;
}) {
  const [selNode, setSelNode] = useState<string | null>(null);
  return (
    <section className="tech" id="ws-tech" aria-labelledby="h-tech">
      <button
        type="button"
        className="tech-toggle"
        aria-expanded={open}
        aria-controls="tech-body"
        onClick={onToggle}
      >
        <span className="t-ico">
          <Icon name="cpu" />
        </span>
        <span>
          <span className="t-title" id="h-tech">
            Technical details
          </span>
          <span className="t-sub">
            Workflow steps, customer evidence, retrieval scoring and run metadata — as returned by the API
          </span>
        </span>
        <Icon name="chevR" className="chev" />
      </button>
      {open && (
        <div className="tech-body" id="tech-body">
          <div className="tabs" role="tablist" aria-label="Technical details">
            {TABS.map(([k, l]) => (
              <button
                key={k}
                type="button"
                className="tab"
                role="tab"
                id={`ttab-${k}`}
                aria-selected={tab === k}
                aria-controls="tech-panel"
                onClick={() => onTab(k)}
              >
                {l}
              </button>
            ))}
          </div>
          <div className="tech-panel" role="tabpanel" id="tech-panel" aria-labelledby={`ttab-${tab}`}>
            {tab === 'workflow' && (
              <>
                <ConfigLine run={run} />
                <JourneyDiagram
                  id="ws-journey"
                  run={journeyView(run)}
                  onSelect={setSelNode}
                  selectedId={selNode}
                />
                <div className="trace">
                  <div className="pane-head">
                    <span className="pane-title">Run steps</span>
                    <span className="pane-sub">
                      {plural(run.diagnostics?.nodes.length ?? 0, 'recorded step')} · real durations from
                      diagnostics.nodes (start offsets are not recorded)
                    </span>
                  </div>
                  <Timeline run={run} />
                </div>
              </>
            )}
            {tab === 'evidence' && <CustomerEvidenceTab run={run} />}
            {tab === 'retrieval' && (
              <>
                <div className="tech-note">
                  <Icon name="info" size="xs" />
                  Deterministic hybrid retrieval · values from this run’s retrieval summary and citations
                </div>
                <RetrievalTab run={run} />
              </>
            )}
            {tab === 'run' && (
              <RunTab
                run={run}
                history={history}
                audit={audit}
                selectedId={selectedId}
                onSelectRun={onSelectRun}
              />
            )}
          </div>
        </div>
      )}
    </section>
  );
}

export type { Tab as TechTab };
