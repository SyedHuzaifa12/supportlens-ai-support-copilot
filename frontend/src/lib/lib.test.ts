import { describe, expect, it } from 'vitest';
import {
  completedRun,
  evidenceAgentTrace,
  failedRun,
  pendingAction,
  runSummaries,
  ticketSummaries,
} from '../test/fixtures';
import { parseRun, parseTicketList } from '../api/guards';
import { applyClientFilters, matchesQuery } from '../features/tickets/ticketFilters';
import {
  deriveStages,
  isClarification,
  journeyView,
  optionalAgents,
  pendingActions,
} from '../features/investigation/runView';
import { deriveQueue } from '../features/overview/queue';
import { matchesFamily } from '../features/audit/auditFilters';
import { groupCitedDocuments } from '../features/knowledge/citedDocuments';
import { allCitedIds, buildLedger, citedBy } from './evidence';
import { IDEMPOTENCY_KEY_PATTERN, newIdempotencyKey } from './idempotency';
import { durationMs, fmtMs, fmtTime } from './format';

describe('guards', () => {
  it('normalises fields an older backend omits (tool_calls, fallback_used, agentic)', () => {
    const raw = { ...completedRun() } as Record<string, unknown>;
    delete raw.tool_calls;
    delete raw.fallback_used;
    delete raw.agentic;
    const r = parseRun(raw);
    expect(r.tool_calls).toEqual([]);
    expect(r.fallback_used).toBe(false);
    expect(r.agentic).toBeNull();
  });
  it('rejects a run without an id and a ticket with an unknown priority', () => {
    expect(() => parseRun({ status: 'RUNNING' })).toThrow(/run_id/);
    expect(() =>
      parseTicketList({ items: [{ ...ticketSummaries[0], priority: 'p0' }], limit: 1, offset: 0 }),
    ).toThrow(/priority/);
  });
});

describe('ticket filtering (client-side over the loaded page)', () => {
  it('matches ref, subject, customer and integration', () => {
    expect(matchesQuery(ticketSummaries[0]!, 'ns-1001')).toBe(true);
    expect(matchesQuery(ticketSummaries[0]!, 'acme')).toBe(true);
    expect(matchesQuery(ticketSummaries[0]!, 'crm_sync')).toBe(true);
    expect(matchesQuery(ticketSummaries[0]!, 'delta')).toBe(false);
  });
  it('filters by priority and sorts by priority, then newest', () => {
    const out = applyClientFilters(ticketSummaries, { q: '', priority: 'all', sort: 'priority', dir: 1 });
    expect(out.map((t) => t.priority)).toEqual(['urgent', 'normal', 'low']);
    expect(
      applyClientFilters(ticketSummaries, { q: '', priority: 'low', sort: 'created', dir: 1 }),
    ).toHaveLength(1);
    const desc = applyClientFilters(ticketSummaries, { q: '', priority: 'all', sort: 'ref', dir: -1 });
    expect(desc[0]!.ticket_ref).toBe('NS-1004');
  });
});

describe('evidence ledger', () => {
  it('assigns E/K aliases in ledger order and finds where an id is cited', () => {
    const run = completedRun();
    const l = buildLedger(run);
    expect(l.customer.map((i) => i.alias)).toEqual(['E1', 'E2']);
    expect(l.knowledge.map((i) => i.alias)).toEqual(['K1']);
    expect(l.byId.get('connector:c1')?.alias).toBe('E2');
    expect(citedBy(run, 'connector:c1').map((c) => c.where)).toEqual([
      'Diagnosis · confirmed fact',
      'Diagnosis · hypothesis',
      'Resolution',
    ]);
    expect(allCitedIds(run).sort()).toEqual(['connector:c1', 'kb:k1']);
  });
  it('handles empty evidence', () => {
    const l = buildLedger({ customer_evidence: [], knowledge_citations: [] });
    expect(l.items).toEqual([]);
  });
});

describe('run view derivations', () => {
  it('marks all four stages done for a completed run', () => {
    expect(deriveStages(completedRun(), false).map((s) => s.state)).toEqual(['done', 'done', 'done', 'done']);
  });
  it('marks the failing stage and leaves the rest without a step record', () => {
    const s = deriveStages(failedRun(), false);
    expect(s[0]!.state).toBe('failed');
    expect(s.slice(1).map((x) => x.state)).toEqual(['unknown', 'unknown', 'unknown']);
  });
  it('shows every stage as pending while the synchronous request is in flight (no fake progress)', () => {
    expect(deriveStages(undefined, true).every((s) => s.state === 'pending')).toBe(true);
  });
  it('reports optional agents as not run when the run has no agentic trace', () => {
    const o = optionalAgents(completedRun());
    expect(o).toMatchObject({
      traced: false,
      evidenceAgent: false,
      knowledgeAgent: false,
      critic: false,
      supervisorDecisions: [],
    });
    const j = journeyView(completedRun());
    expect(j.states.critic?.st).toBe('off');
    expect(j.optionalRan).toEqual({ evidence_agent: false, knowledge_agent: false, critic: false });
    expect(j.states.human?.st).toBe('none');
  });
  it('reports the Evidence Agent as run only when the trace says so', () => {
    const run = completedRun({ agentic: evidenceAgentTrace, tool_calls: evidenceAgentTrace.tool_calls });
    expect(optionalAgents(run).evidenceAgent).toBe(true);
    expect(journeyView(run).optionalRan.evidence_agent).toBe(true);
  });
  it('detects a clarification run and pending actions', () => {
    const run = completedRun({
      diagnosis: { ...completedRun().diagnosis!, status: 'INSUFFICIENT_EVIDENCE', overall_confidence: 'LOW' },
      proposed_actions: [pendingAction()],
    });
    expect(isClarification(run)).toBe(true);
    expect(pendingActions(run)).toHaveLength(1);
    expect(journeyView(run).states.human?.st).toBe('awaiting');
  });
});

describe('overview queue (derived from latest runs only)', () => {
  it('lists pending simulated actions, failures, clarifications and unanalysed tickets', () => {
    const [t1, t2, t3] = ticketSummaries;
    const q = deriveQueue([
      {
        ticket: t1!,
        runs: runSummaries,
        latest: runSummaries[0],
        detail: completedRun({ proposed_actions: [pendingAction()] }),
        error: false,
      },
      { ticket: t2!, runs: [], latest: null, detail: undefined, error: false },
      { ticket: t3!, runs: [runSummaries[1]!], latest: runSummaries[1], detail: failedRun(), error: false },
    ]);
    expect(q.map((i) => i.title)).toEqual([
      'Decide: create escalation (simulated)',
      'Not analysed yet',
      'Latest analysis failed — LLM_PROVIDER_ERROR',
    ]);
  });
});

describe('audit and knowledge helpers', () => {
  const ev = (event_type: string, actor: string | null) => ({
    event_id: 'e',
    event_type,
    actor_user_id: actor,
    created_at: '2026-11-19T00:00:00Z',
    payload: {},
  });
  it('filters audit events by family', () => {
    expect(matchesFamily(ev('action.approved', 'u1'), 'human')).toBe(true);
    expect(matchesFamily(ev('action.proposed', null), 'human')).toBe(false);
    expect(matchesFamily(ev('action.execution_succeeded', null), 'actions')).toBe(true);
    expect(matchesFamily(ev('analysis.verification_completed', null), 'analysis')).toBe(true);
  });
  it('groups cited chunks by document', () => {
    const run = completedRun();
    const docs = groupCitedDocuments([
      { ticket: ticketSummaries[0]!, runId: run.run_id, citations: run.knowledge_citations },
      { ticket: ticketSummaries[1]!, runId: 'r2', citations: run.knowledge_citations },
    ]);
    expect(docs).toHaveLength(1);
    expect(docs[0]!.tickets.size).toBe(2);
    expect(docs[0]!.chunks.size).toBe(1);
  });
});

describe('formatting and keys', () => {
  it('formats UTC times and durations', () => {
    expect(fmtTime('2026-11-17T11:30:00Z')).toBe('17 Nov 11:30');
    expect(fmtMs(850)).toBe('850 ms');
    expect(fmtMs(103_700)).toBe('103.7 s');
    expect(durationMs('2026-11-19T06:38:55Z', null)).toBeNull();
  });
  it('generates idempotency keys the backend accepts, unique per decision', () => {
    const a = newIdempotencyKey('approve');
    const b = newIdempotencyKey('approve');
    expect(a).toMatch(IDEMPOTENCY_KEY_PATTERN);
    expect(a).not.toBe(b);
  });
});
