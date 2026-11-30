/**
 * Pure derivations from a run response. Everything here reads fields the API actually returns; when a field
 * is absent the derived value says "unknown" rather than inventing one.
 */
import type { JourneyId, JourneyRunView, JourneyState } from '../../components/flow/JourneyDiagram';
import { isFailedRun, isTerminalRun } from '../../lib/labels';
import type { AnalysisRunResponse, NodeTiming } from '../../types/api';

export type StageState = 'done' | 'failed' | 'skipped' | 'pending' | 'unknown';
export interface Stage {
  label: string;
  state: StageState;
  degraded: boolean;
}

const STAGES: [string, string[]][] = [
  ['Understand ticket', ['validate_and_classify']],
  ['Gather evidence', ['fetch_customer_context', 'retrieve_knowledge', 'refine_retrieval']],
  ['Diagnose', ['diagnose_issue', 'critique_diagnosis', 'revise_diagnosis']],
  ['Draft and verify', ['draft_resolution', 'draft_clarification', 'verify_evidence_references']],
];

export function nodeTimings(run: AnalysisRunResponse | undefined): NodeTiming[] {
  return run?.diagnostics?.nodes ?? [];
}

/** Four plain-language stages, from the persisted per-node timings and the run's error list. */
export function deriveStages(run: AnalysisRunResponse | undefined, analysing: boolean): Stage[] {
  if (!run || analysing) return STAGES.map(([label]) => ({ label, state: 'pending', degraded: false }));
  const nodes = nodeTimings(run);
  const errorNodes = new Set(run.errors.map((e) => e.node));
  if (!nodes.length) {
    // No step record (e.g. the run failed before anything was persisted): say so, don't guess.
    return STAGES.map(([label, ns]) => ({
      label,
      state: ns.some((n) => errorNodes.has(n)) ? 'failed' : 'unknown',
      degraded: false,
    }));
  }
  let afterFail = false;
  return STAGES.map(([label, ns]) => {
    if (afterFail) return { label, state: 'skipped', degraded: false };
    const present = nodes.filter((n) => ns.includes(n.node));
    const failed =
      present.some((n) => n.status === 'failed') ||
      (isFailedRun(run.status) && ns.some((n) => errorNodes.has(n)));
    if (failed) {
      afterFail = true;
      return { label, state: 'failed', degraded: false };
    }
    if (!present.length) return { label, state: 'skipped', degraded: false };
    if (present.every((n) => n.status === 'skipped')) return { label, state: 'skipped', degraded: false };
    return { label, state: 'done', degraded: present.some((n) => n.status === 'degraded') };
  });
}

export function isClarification(run: AnalysisRunResponse): boolean {
  return (
    nodeTimings(run).some((n) => n.node === 'draft_clarification') ||
    run.diagnosis?.status === 'INSUFFICIENT_EVIDENCE'
  );
}

/** What the run's own trace says about optional components. No trace = they did not run. */
export function optionalAgents(run: AnalysisRunResponse) {
  const a = run.agentic ?? null;
  const toolCalls = run.tool_calls ?? a?.tool_calls ?? [];
  return {
    traced: a !== null,
    mode: a?.orchestration_mode ?? null,
    evidenceAgent:
      Boolean(a?.evidence_agent && a.evidence_agent.mode_used !== 'disabled') || toolCalls.length > 0,
    knowledgeAgent: Boolean(a?.knowledge),
    critic: Boolean(a?.critic?.invoked),
    criticTraced: Boolean(a?.critic),
    supervisorDecisions: a?.supervisor_decisions ?? [],
    toolCalls,
    fallbackUsed: run.fallback_used === true || a?.fallback_used === true,
    fallbackEvents: a?.fallback_events ?? [],
  };
}

function nodeState(n: NodeTiming | undefined, runFailed: boolean): JourneyState {
  if (!n) return runFailed ? 'skipped' : 'skipped';
  if (n.status === 'failed') return 'failed';
  if (n.status === 'skipped') return 'skipped';
  return 'done';
}

/** Journey diagram state for a run (Technical details › Workflow). */
export function journeyView(run: AnalysisRunResponse): JourneyRunView {
  const nodes = nodeTimings(run);
  const by = (name: string) => nodes.find((n) => n.node === name);
  const failed = isFailedRun(run.status);
  const opt = optionalAgents(run);
  const resolutionNode = by('draft_clarification') ?? by('draft_resolution');
  const states: JourneyRunView['states'] = {
    intake: { st: 'done' },
    triage: {
      st: nodeState(by('validate_and_classify'), failed),
      durMs: by('validate_and_classify')?.duration_ms,
    },
    evidence: {
      st: nodeState(by('fetch_customer_context'), failed),
      durMs: by('fetch_customer_context')?.duration_ms,
    },
    knowledge: {
      st: nodeState(by('retrieve_knowledge'), failed),
      durMs: by('retrieve_knowledge')?.duration_ms,
    },
    diagnosis: { st: nodeState(by('diagnose_issue'), failed), durMs: by('diagnose_issue')?.duration_ms },
    critic: opt.critic
      ? { st: nodeState(by('critique_diagnosis'), failed), durMs: by('critique_diagnosis')?.duration_ms }
      : { st: 'off' },
    resolution: { st: nodeState(resolutionNode, failed), durMs: resolutionNode?.duration_ms },
    verifier: {
      st: nodeState(by('verify_evidence_references'), failed),
      durMs: by('verify_evidence_references')?.duration_ms,
    },
    // The finalizer's own timing is never persisted; a stored result document means it ran.
    finalizer: {
      st: run.diagnostics && isTerminalRun(run.status) ? 'done' : failed ? 'skipped' : 'pending',
      durMs: null,
    },
  };
  // A failed step marks everything after it "not reached"
  const order: JourneyId[] = [
    'triage',
    'evidence',
    'knowledge',
    'diagnosis',
    'critic',
    'resolution',
    'verifier',
    'finalizer',
  ];
  let after = false;
  for (const id of order) {
    const s = states[id];
    if (after && s && s.st !== 'off') states[id] = { st: 'skipped' };
    if (s?.st === 'failed') after = true;
  }
  const actions = run.proposed_actions;
  states.human = !isTerminalRun(run.status)
    ? { st: 'pending' }
    : actions.length === 0
      ? { st: 'none' }
      : { st: actions.some((a) => a.approval_status === 'pending') ? 'awaiting' : 'done' };
  return {
    states,
    resolutionTitle: by('draft_clarification') ? 'Clarification Agent' : undefined,
    optionalRan: {
      evidence_agent: opt.evidenceAgent,
      knowledge_agent: opt.knowledgeAgent,
      critic: opt.critic,
    },
  };
}

export function pendingActions(run: AnalysisRunResponse | undefined) {
  return (run?.proposed_actions ?? []).filter((a) => a.approval_status === 'pending');
}
