/**
 * "One ticket's journey" — shared by the Architecture page (responsibilities) and the investigation workspace
 * (per-run states). Optional agents render as off unless `preview` is set or the run data says they ran.
 */
import { useRef } from 'react';
import { Icon, type IconName } from '../Icon';
import { useFlowEdges, type FlowEdge, type FlowEdgeClass } from './useFlowEdges';
import { FLOW_ORDER } from './journeyModel';

export type JourneyId =
  | 'intake'
  | 'triage'
  | 'evidence'
  | 'knowledge'
  | 'diagnosis'
  | 'critic'
  | 'resolution'
  | 'verifier'
  | 'finalizer'
  | 'human';
export type JourneyState =
  | 'done'
  | 'running'
  | 'pending'
  | 'failed'
  | 'skipped'
  | 'off'
  | 'awaiting'
  | 'none';

export interface JourneyRunView {
  states: Partial<Record<JourneyId, { st: JourneyState; durMs?: number | null }>>;
  resolutionTitle?: string;
  optionalRan: { evidence_agent: boolean; knowledge_agent: boolean; critic: boolean };
}

type Kind = 'llm' | 'det' | 'opt' | 'human' | 'input';
type Resp = 'start' | 'decide' | 'challenge' | 'propose' | 'approve' | 'retrieve' | 'validate' | 'persist';
type OptId = 'evidence_agent' | 'knowledge_agent';

interface FlowNode {
  title: string;
  glyph: string;
  kind: Kind;
  role: string;
  resp: Resp;
  opt?: OptId;
}

const FLOW_NODES: Record<JourneyId, FlowNode> = {
  intake: {
    title: 'Ticket intake',
    glyph: 'TK',
    kind: 'input',
    role: 'Opens one run, scoped to the ticket’s tenant',
    resp: 'start',
  },
  triage: {
    title: 'Triage Agent',
    glyph: 'TR',
    kind: 'llm',
    role: 'Classifies the issue and plans the checks',
    resp: 'decide',
  },
  evidence: {
    title: 'Customer evidence',
    glyph: 'CE',
    kind: 'det',
    role: 'Fixed, tenant-scoped reads of customer data',
    resp: 'retrieve',
    opt: 'evidence_agent',
  },
  knowledge: {
    title: 'Hybrid RAG',
    glyph: 'KR',
    kind: 'det',
    role: 'Dense + BM25 → RRF → cross-encoder rerank',
    resp: 'retrieve',
    opt: 'knowledge_agent',
  },
  diagnosis: {
    title: 'Diagnosis Agent',
    glyph: 'DX',
    kind: 'llm',
    role: 'Grounded diagnosis, or abstains',
    resp: 'decide',
  },
  critic: {
    title: 'Critic Agent',
    glyph: 'CR',
    kind: 'opt',
    role: 'Challenges the diagnosis · at most one revision',
    resp: 'challenge',
  },
  resolution: {
    title: 'Resolution / Clarification',
    glyph: 'RS',
    kind: 'llm',
    role: 'Drafts next steps, reply and proposals',
    resp: 'propose',
  },
  verifier: {
    title: 'Grounding Verifier',
    glyph: 'GV',
    kind: 'det',
    role: 'Checks every citation against this run',
    resp: 'validate',
  },
  finalizer: {
    title: 'Finalizer',
    glyph: 'FN',
    kind: 'det',
    role: 'Saves the run, proposals and audit events',
    resp: 'persist',
  },
  human: {
    title: 'Human review',
    glyph: 'HR',
    kind: 'human',
    role: 'Approves or rejects each proposed action',
    resp: 'approve',
  },
};

const OPT_LABEL: Record<OptId, { mono: string; short: string }> = {
  evidence_agent: { mono: 'EA', short: 'Evidence Agent' },
  knowledge_agent: { mono: 'KA', short: 'Knowledge Agent' },
};

const RESP: Record<Resp, [IconName, string, 'ctl' | 'dec']> = {
  start: ['play', 'Starts the run', 'ctl'],
  decide: ['target', 'Decides', 'dec'],
  challenge: ['git', 'Challenges', 'dec'],
  propose: ['zap', 'Proposes', 'dec'],
  approve: ['user', 'Approves', 'dec'],
  retrieve: ['search', 'Retrieves only', 'ctl'],
  validate: ['shieldCheck', 'Validates only', 'ctl'],
  persist: ['database', 'Persists only', 'ctl'],
};

const KIND_TAG: Record<Kind, string> = {
  llm: 'LLM',
  det: 'Code',
  opt: 'Optional',
  human: 'Human',
  input: 'Entry',
};

const ST_VIEW: Record<JourneyState, [IconName, string]> = {
  done: ['check', 'Done'],
  running: ['loader', 'Running'],
  pending: ['dashed', 'Waiting'],
  failed: ['xCircle', 'Failed'],
  skipped: ['minus', 'Not reached'],
  off: ['minus', 'Off — not run'],
  awaiting: ['clock', 'Awaiting you'],
  none: ['minus', 'Nothing to approve'],
};

function fmtSec(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`;
}

function stateOf(run: JourneyRunView | undefined, id: JourneyId): JourneyState | null {
  if (!run) return null;
  return run.states[id]?.st ?? (id === 'critic' ? 'off' : 'skipped');
}

function journeyEdges(run: JourneyRunView | undefined, preview: boolean): FlowEdge[] {
  const edges: FlowEdge[] = [];
  for (let i = 0; i < FLOW_ORDER.length - 1; i += 1) {
    const a = FLOW_ORDER[i]!;
    const b = FLOW_ORDER[i + 1]!;
    let cls: FlowEdgeClass = 'main';
    if (a === 'critic' || b === 'critic') {
      cls = preview || (run && stateOf(run, 'critic') !== 'off') ? 'opt' : 'muted';
    } else if (b === 'human') cls = 'human';
    else if (FLOW_NODES[a].kind === 'det' && FLOW_NODES[b].kind === 'det') cls = 'code';
    if (run) {
      const sa = stateOf(run, a);
      const sb = stateOf(run, b);
      if (!['done', 'running', 'awaiting', 'none'].includes(sb ?? '') || sa !== 'done') cls = 'muted';
    }
    edges.push([a, b, cls]);
  }
  return edges;
}

export function JourneyDiagram({
  id,
  run,
  preview = false,
  onSelect,
  selectedId,
}: {
  id: string;
  run?: JourneyRunView;
  preview?: boolean;
  onSelect?: (id: string) => void;
  selectedId?: string | null;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useFlowEdges(ref, journeyEdges(run, preview));

  return (
    <div className={`flow journey${run ? ' compact' : ''}`} id={id} ref={ref}>
      {FLOW_ORDER.map((nid) => {
        const n = FLOW_NODES[nid];
        const title = nid === 'resolution' && run?.resolutionTitle ? run.resolutionTitle : n.title;
        const stInfo = run ? (run.states[nid] ?? { st: stateOf(run, nid) ?? 'skipped' }) : null;
        const st = stInfo?.st ?? null;
        const off = n.kind === 'opt' && !preview && !(run && st && st !== 'off');
        const optOn = n.opt ? preview || Boolean(run?.optionalRan[n.opt]) : false;
        let foot;
        if (st) {
          const [ic, lbl] = ST_VIEW[st];
          foot = (
            <span className={`fn-state s-${st}`}>
              <Icon name={ic} className={st === 'running' ? 'spin' : ''} />
              {lbl}
              {stInfo?.durMs != null ? ` · ${fmtSec(stInfo.durMs)}` : ''}
            </span>
          );
        } else {
          const [ic, lbl, cls] = RESP[n.resp];
          foot = (
            <span className={`fn-resp ${cls}`}>
              <Icon name={ic} />
              {lbl}
            </span>
          );
        }
        const cls = [
          'fnode',
          `k-${n.kind}`,
          off ? 'off' : '',
          st ? `st-${st}` : '',
          n.opt ? 'has-opt' : '',
          selectedId === nid ? 'sel' : '',
        ]
          .filter(Boolean)
          .join(' ');
        const aria = `${title}, ${KIND_TAG[n.kind]}${off ? ', off by default' : ''}${st ? `, ${ST_VIEW[st][1]}` : ''}`;
        return (
          <div className="fcell" data-fid={nid} key={nid}>
            <button type="button" className={cls} aria-label={aria} onClick={() => onSelect?.(nid)}>
              <span className="fn-top">
                <span className="fn-glyph">
                  {n.kind === 'human' ? <Icon name="user" size="sm" /> : n.glyph}
                </span>
                <span className="fn-tag">
                  {KIND_TAG[n.kind]}
                  {n.kind === 'opt' ? (preview ? ' · preview' : ' · off') : ''}
                </span>
              </span>
              <span className="fn-title">{title}</span>
              <span className="fn-role">{n.role}</span>
              {foot}
            </button>
            {n.opt && (
              <button
                type="button"
                className={`fopt${optOn ? ' on' : ''}${selectedId === n.opt ? ' sel' : ''}`}
                onClick={() => onSelect?.(n.opt!)}
                aria-label={`${OPT_LABEL[n.opt].short}: ${optOn ? (preview ? 'preview' : 'ran in this run') : 'off'}`}
              >
                <span className="fo-glyph">{OPT_LABEL[n.opt].mono}</span>
                <span className="grow">{OPT_LABEL[n.opt].short}</span>
                <span className="fo-state">{optOn ? (preview ? 'preview' : 'ran') : 'off'}</span>
              </button>
            )}
          </div>
        );
      })}
    </div>
  );
}
