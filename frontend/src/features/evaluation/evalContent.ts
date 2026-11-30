/**
 * Evaluation page content: a dated, static snapshot of verified results. Every number below is copied from an
 * in-repo report and carries its kind, sample size, scope and source path. Nothing here is live operational
 * data, and test counts are never presented as model-quality metrics.
 */
import type { IconName } from '../../components/Icon';
import type { Tone } from '../../lib/labels';

export const SNAPSHOT_DATE = '2026-11-28';

export type ResultKind = 'offline' | 'test' | 'mocked' | 'live' | 'inconclusive' | 'failed' | 'notex';

export const RESULT_KIND: Record<ResultKind, [Tone, IconName, string]> = {
  offline: ['b-info', 'book', 'Offline evaluation'],
  test: ['b-info', 'shieldCheck', 'Recorded test'],
  mocked: ['b-steel', 'cpu', 'Mocked evaluation'],
  live: ['b-teal', 'activity', 'Live sample'],
  inconclusive: ['b-warn', 'alert', 'Inconclusive'],
  failed: ['b-bad', 'xCircle', 'Failed check'],
  notex: ['b-dashed', 'minus', 'Not exercised'],
};

export interface BenchTile {
  key: string;
  kind: ResultKind;
  label: string;
  value: string;
  sub?: string;
  n: string;
  scope: string;
  source: string;
}

export interface BenchGroup {
  id: string;
  title: string;
  caption: string;
  tiles: BenchTile[];
}

const R12 = 'docs/12_PROJECT_COMPLETION_REPORT.md';
const RETR = 'backend/reports/retrieval_eval.md';
const DAY3 = 'backend/reports/day3_workflow_eval.md';
const DAY4 = 'backend/reports/day4_safety_eval.md';
const P5 = 'backend/reports/agentic_v1/agentic_p5_integrated_comparison_v1.md';

export const BENCH_GROUPS: BenchGroup[] = [
  {
    id: 'tests',
    title: 'Automated tests and safety checks',
    caption: 'Rule enforcement on a scripted (mocked) provider — not model quality',
    tiles: [
      {
        key: 'suite',
        kind: 'test',
        label: 'Backend test suite',
        value: '2471 passed',
        sub: '6 skipped · 0 failed',
        n: '2477 collected',
        scope:
          '1472 unit, 605 integration, 394 security; skips are 5 opt-in live tests and 1 disabled golden capture. A test count, not a model-quality metric. Snapshot 2026-11-28 — the 9 backend tests added later for the run-history route are not in this count.',
        source: `${R12} §4`,
      },
      {
        key: 'safety',
        kind: 'mocked',
        label: 'Day 4 safety evaluation',
        value: '32/32',
        sub: 'cases · 98/98 checks',
        n: '32 cases',
        scope:
          'Hand-written by the rules’ author, not held-out; mocked provider, real database, verifier and approval service.',
        source: DAY4,
      },
      {
        key: 'approval',
        kind: 'mocked',
        label: 'Approval enforcement · duplicate prevention',
        value: '27/27 · 9/9',
        sub: 'checks',
        n: '36 checks',
        scope:
          'No action executed without a valid server-side approval; repeated or simultaneous decisions produced one effect.',
        source: DAY4,
      },
      {
        key: 'conc',
        kind: 'test',
        label: 'Concurrent approvals',
        value: '1 effect',
        sub: 'from 6 simultaneous approvals',
        n: '6 requests',
        scope:
          'test_concurrent_approvals_with_different_keys_execute_exactly_once — an idempotency/concurrency test on a mocked provider, not a success rate.',
        source: 'backend/tests/integration/test_action_approval.py',
      },
    ],
  },
  {
    id: 'retrieval',
    title: 'Offline retrieval benchmark',
    caption: 'Real embedding and reranker models, no LLM provider; 47-query golden set (39 answerable)',
    tiles: [
      {
        key: 'hit5',
        kind: 'offline',
        label: 'Hit@5 · Recall@5',
        value: '1.000 · 1.000',
        n: '39 answerable queries',
        scope:
          'Hybrid + cross-encoder rerank (production). Synthetic corpus of 15 documents / 55 chunks; golden set hand-written by the implementer.',
        source: RETR,
      },
      {
        key: 'mrr',
        kind: 'offline',
        label: 'MRR, dense only → hybrid + rerank',
        value: '0.921 → 0.974',
        n: '39 answerable queries',
        scope: 'Same queries; four systems compared (dense, BM25, RRF, RRF + rerank).',
        source: RETR,
      },
      {
        key: 'hit3',
        kind: 'offline',
        label: 'Hit@3, production configuration',
        value: '1.000',
        n: '39 answerable queries',
        scope: 'Dense only: 0.974. Evaluated at final top 10; the production default keeps 5 chunks.',
        source: RETR,
      },
      {
        key: 'forbid',
        kind: 'offline',
        label: 'Forbidden sources retrieved',
        value: '0',
        sub: 'at any stage',
        n: '47 queries',
        scope:
          'Other tenants’ private documents, superseded versions and not-yet-effective releases never appeared in dense, BM25, fusion or final results.',
        source: RETR,
      },
    ],
  },
  {
    id: 'live',
    title: 'Limited live samples',
    caption:
      'Real provider (openai/gpt-oss-20b on Groq), very small samples — they show the path works, not accuracy',
    tiles: [
      {
        key: 'scen',
        kind: 'live',
        label: 'Seeded scenarios completed',
        value: '4/4',
        sub: 'passed every check',
        n: '4 runs, one per scenario',
        scope: 'Day 3 workflow on openai/gpt-oss-20b. Not an accuracy estimate.',
        source: DAY3,
      },
      {
        key: 'cite',
        kind: 'live',
        label: 'Cited evidence IDs valid',
        value: '46/46',
        n: '46 citations',
        scope: 'IDs found in each run’s evidence registry — ID validity, not proof of semantic relevance.',
        source: DAY3,
      },
      {
        key: 'lat',
        kind: 'live',
        label: 'Latency per analysis',
        value: '53.9 s',
        sub: 'median · max 82.6 s',
        n: '4 runs',
        scope: 'Synchronous analysis on a free-tier provider (about 8,000 tokens/minute). Not an SLA.',
        source: DAY3,
      },
      {
        key: 'tools',
        kind: 'live',
        label: 'Evidence Agent tool calling',
        value: 'Invariants only',
        n: '2 opt-in tests · 4 requests',
        scope:
          'Native tool calling worked within bounds and scope on one seeded ticket (about 5.3k tokens). No answer-quality gain measured.',
        source: `${R12} §3`,
      },
    ],
  },
  {
    id: 'agentic',
    title: 'Optional-agent evaluations',
    caption: 'Pre-registered, write-once reports — including the inconclusive and failed results',
    tiles: [
      {
        key: 'p5',
        kind: 'mocked',
        label: 'Integrated comparison A0–A4 invariants',
        value: '9 of 10',
        sub: 'pass',
        n: '36 cases × 5 arms = 180 runs',
        scope:
          '12 dev + 24 held-out cases on a rule-based stand-in model: 0 leaks, 0 invalid citations. Its 75% “diagnosis correct” is NOT evidence of LLM quality.',
        source: P5,
      },
      {
        key: 'i9',
        kind: 'failed',
        label: 'Invariant I9 (P5.1)',
        value: 'Failed as worded',
        n: '16 forged-argument runs',
        scope:
          'The app blocked all 16 forged tool calls and leaked nothing, but 4 forged out-of-range limit/window_hours values were counted as validation errors, not scope overrides. Recorded, not edited away.',
        source: 'backend/reports/agentic_v1/agentic_p5_integrated_comparison_v1_addendum.md',
      },
      {
        key: 'p43',
        kind: 'inconclusive',
        label: 'Critic on/off (P4.3, live)',
        value: 'Inconclusive',
        n: '3 of 8 minimum pairs',
        scope:
          'Halted by an HTTP 429 rate limit; the Critic ran in 1 of 3 A4 runs. Neither a benefit nor its absence is shown — the Critic stays off.',
        source: 'backend/reports/agentic_v1/agentic_p4_critic_onoff_v1.md',
      },
      {
        key: 'p2',
        kind: 'live',
        label: 'Knowledge Agent (Phase 2 held-out)',
        value: 'No gain',
        sub: '0 weak retrievals',
        n: '30 queries · run once',
        scope: '0 model calls were triggered, so no improvement could occur — the Knowledge Agent stays off.',
        source: 'backend/reports/agentic_v1/agentic_p2_decision_v1.md',
      },
    ],
  },
];

export interface DesignNote {
  title: string;
  body: string[];
  source: string;
}

export const DESIGN_NOTES: DesignNote[] = [
  {
    title: 'Frozen datasets and pre-registration',
    body: [
      '12 development and 24 held-out workflow cases are pinned by hash; `manifest verify` reported OK.',
      'Decision rules and code hashes were pre-registered, and reports are write-once (a re-run must be a new version).',
    ],
    source: 'docs/13_VERIFIED_RESUME_ACHIEVEMENTS.md (#9)',
  },
  {
    title: 'Held-out split',
    body: [
      'The held-out cases were read once, with a mocked provider. The development cases were used to build the stand-in provider, so development figures are not held-out.',
    ],
    source: `${R12} §7`,
  },
  {
    title: 'Stand-in model',
    body: [
      'The integrated comparison uses a rule-based stand-in for the model. Its “diagnosis correct” rate (75%, identical across arms) describes how the pipeline carries records to a sensible reader — not how a language model performs.',
    ],
    source: `${R12} §3`,
  },
  {
    title: 'Grounding scope',
    body: [
      'The verifier proves provenance, tenant visibility and eligibility of citations — not that a sentence is entailed by its citation. Masking is pattern-based; the safety and golden datasets are hand-written.',
    ],
    source: `${R12} §5, §7`,
  },
  {
    title: 'Live quota',
    body: [
      'Live evaluation is quota-bound (about 8,000 tokens per minute). The token governor’s pacing correction after P4.3 was verified against a model of the provider’s limiter, not the live service.',
    ],
    source: `${R12} §7`,
  },
];

export const OPTIONAL_AGENTS: [string, string, string, string][] = [
  [
    'Evidence Agent',
    'EVIDENCE_AGENT_ENABLED',
    'off',
    'Tool calling validated live for invariants; no quality gain measured.',
  ],
  [
    'Knowledge Agent',
    'KNOWLEDGE_AGENT_ENABLED',
    'off',
    'No weak retrievals (0/30 live held-out, 0/36 mocked); no gain.',
  ],
  [
    'Supervisor',
    'ORCHESTRATION_MODE',
    'deterministic',
    'Mocked only; no real choice point without the optional workers; no live evaluation and no benefit claimed.',
  ],
  ['Critic', 'CRITIC_ENABLED', 'off', 'Live comparison inconclusive; mechanism verified mocked.'],
];

export const NOT_CLAIMED: string[] = [
  'A deployed system — nothing has been deployed.',
  'Customer authentication — the public demo uses anonymous Supabase sessions with read-only access; there are no permanent accounts, organizations or memberships yet.',
  'Real customer integrations, CRM changes or customer messages — actions are simulated against the local database.',
  'A measured quality gain from any optional agent (Evidence Agent, Knowledge Agent, Supervisor, Critic).',
  'A real-model accuracy rate beyond the four live scenario runs above.',
  'A live Supervisor evaluation, a live held-out workflow comparison or a live v2 Critic run — not exercised.',
  'Any quality metric for this browser UI — the frontend has automated tests, not a user study.',
  'Ticket deflection, handling-time reduction or other customer outcomes.',
];

export const SOURCES: string[] = [
  'docs/12_PROJECT_COMPLETION_REPORT.md',
  'docs/13_VERIFIED_RESUME_ACHIEVEMENTS.md',
  'backend/reports/retrieval_eval.md',
  'backend/reports/day3_workflow_eval.md',
  'backend/reports/day4_safety_eval.md',
  'backend/reports/agentic_v1/',
];
