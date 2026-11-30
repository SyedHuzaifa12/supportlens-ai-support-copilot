/**
 * Architecture — how SupportLens works. Static, documentation-backed explanation (backend source, docs/12,
 * docs/14). Nothing on this page is a live measurement or a read of the running server's configuration.
 * Level 1: tour and diagrams. Level 2: select any component for inputs, outputs, technology and limits.
 */
import { useRef, useState, type ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import { Icon, type IconName } from '../../components/Icon';
import { Drawer } from '../../components/overlays';
import { Badge, Callout } from '../../components/ui';
import { JourneyDiagram } from '../../components/flow/JourneyDiagram';
import { FLOW_ORDER } from '../../components/flow/journeyModel';
import { useFlowEdges, type FlowEdge } from '../../components/flow/useFlowEdges';
import { ARCH, CLAIM, DEF_PILL, KIND_LABEL, type ArchDefault } from './archContent';
import '../../styles/architecture-extras.css';

type Open = (id: string) => void;

function prefersReducedMotion(): boolean {
  const m = document.documentElement.dataset.motion;
  if (m === 'reduce') return true;
  if (m === 'full') return false;
  return (
    typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

function ClaimChip({ k }: { k: ArchDefault }) {
  const [tone, icon, label] = CLAIM[k];
  return (
    <Badge tone={tone} icon={icon}>
      {label}
    </Badge>
  );
}

/** The prototype's aperture mark for the Supervisor (decorative). */
function Aperture({ rot = 0, active = true }: { rot?: number; active?: boolean }) {
  const cx = 20;
  const cy = 20;
  const blades = Array.from({ length: 6 }, (_, k) => {
    const a = (k * 60 * Math.PI) / 180;
    const b = ((k * 60 + 118) * Math.PI) / 180;
    const x1 = cx + 16 * Math.cos(a);
    const y1 = cy + 16 * Math.sin(a);
    const x2 = cx + 6.5 * Math.cos(b);
    const y2 = cy + 6.5 * Math.sin(b);
    return <path key={k} d={`M${x1.toFixed(2)} ${y1.toFixed(2)} L${x2.toFixed(2)} ${y2.toFixed(2)}`} />;
  });
  const color = active ? 'var(--accent)' : 'var(--text-3)';
  return (
    <svg className="aperture" viewBox="0 0 40 40" aria-hidden="true">
      <circle cx="20" cy="20" r="18.5" fill="var(--accent-subtle)" stroke="var(--accent-line)" />
      <g
        style={{
          transformOrigin: '20px 20px',
          transform: `rotate(${rot}deg)`,
          transition: 'transform 700ms var(--ease-out)',
        }}
        stroke={color}
        strokeWidth="1.5"
        strokeLinecap="round"
        fill="none"
      >
        {blades}
      </g>
      <circle cx="20" cy="20" r="3.2" fill={color} />
    </svg>
  );
}

function ANode({
  id,
  label,
  sub,
  icon,
  extra,
  fid,
  open,
  selected,
}: {
  id: string;
  label: string;
  sub?: string;
  icon?: IconName;
  extra?: ReactNode;
  fid?: string;
  open: Open;
  selected: string | null;
}) {
  const kind = ARCH[id]?.kind ?? 'infra';
  return (
    <button
      type="button"
      className={`anode k-${kind}${selected === id ? ' sel' : ''}`}
      data-fid={fid ?? id}
      onClick={() => open(id)}
    >
      {icon && (
        <span className="an-ico">
          <Icon name={icon} size="sm" />
        </span>
      )}
      <span className="an-text">
        <b>{label}</b>
        {sub && <small>{sub}</small>}
      </span>
      {extra}
    </button>
  );
}

function Chip({
  id,
  label,
  sub,
  open,
  selected,
}: {
  id: string;
  label: string;
  sub?: string;
  open: Open;
  selected: string | null;
}) {
  const kind = ARCH[id]?.kind ?? 'det';
  return (
    <button
      type="button"
      className={`lg-chip k-${kind}${selected === id ? ' sel' : ''}`}
      onClick={() => open(id)}
    >
      <b>{label}</b>
      {sub && <small>{sub}</small>}
    </button>
  );
}

const Arrow = () => (
  <span className="an-arrow" aria-hidden="true">
    <Icon name="chevR" size="sm" />
  </span>
);

function Band({
  n,
  title,
  sub,
  tint,
  children,
}: {
  n: number;
  title: string;
  sub: string;
  tint: string;
  children: ReactNode;
}) {
  return (
    <section
      className="band"
      style={{ ['--bt' as string]: `var(${tint})` }}
      aria-label={`Layer ${n}: ${title}`}
    >
      <div className="band-label">
        <span className="band-n">{n}</span>
        <b>{title}</b>
        <small>{sub}</small>
      </div>
      <div className="band-body">{children}</div>
    </section>
  );
}

function BandLink({ down, up }: { down: string; up: string }) {
  return (
    <div className="band-link" aria-hidden="true">
      <span>
        <Icon name="arrowD" size="sm" />
        {down}
      </span>
      <span>
        <Icon name="arrowU" size="sm" />
        {up}
      </span>
    </div>
  );
}

// ------------------------------------------------------------------ sections
function Tour() {
  const steps: [IconName, string, string][] = [
    [
      'inbox',
      'A ticket comes in',
      'The engineer opens a ticket. The server fixes its tenant scope before anything runs.',
    ],
    [
      'database',
      'Evidence is gathered',
      'The customer’s own data from read-only queries, plus relevant knowledge from hybrid search.',
    ],
    [
      'target',
      'AI diagnoses, code verifies',
      'LLM workers diagnose and draft a reply; deterministic code checks every citation.',
    ],
    [
      'user',
      'A human decides',
      'Nothing runs until the engineer approves it, and every decision is audited.',
    ],
  ];
  return (
    <ol className="tour pane" aria-label="SupportLens in four steps">
      {steps.map(([ic, t, d], i) => (
        <li className="tour-step" key={t}>
          <span className="ts-n">{i + 1}</span>
          <span className="ts-ico">
            <Icon name={ic} />
          </span>
          <b>{t}</b>
          <p>{d}</p>
        </li>
      ))}
    </ol>
  );
}

function Platform({ open, sel }: { open: Open; sel: string | null }) {
  const p = { open, selected: sel };
  const l6: [string, string, string, IconName][] = [
    ['proposal', 'Proposed action', 'Pending, only if verification passed', 'zap'],
    ['decision', 'Approve or reject', 'Support engineer, in the UI', 'user'],
    ['recheck', 'Server re-check', 'Role · tenant · run · allowlist · policy', 'shield'],
    ['simexec', 'Simulated execution', 'Allowlisted simulators only', 'play'],
    ['idem', 'Idempotency', 'One effect per key', 'hash'],
    ['auditres', 'Audit result', 'Append-only record', 'shieldCheck'],
  ];
  return (
    <section className="arch-sec" id="arch-platform" aria-labelledby="h-platform">
      <div className="arch-sec-head">
        <h2 id="h-platform">Platform architecture</h2>
        <p>
          Six layers, from the engineer’s screen down to the database. Arrows show what calls what. Select any
          component for details.
        </p>
      </div>
      <div className="layers">
        <div className="layers-main">
          <Band n={1} title="User experience" sub="What the engineer sees" tint="--blue">
            <ANode
              id="engineer"
              label="Support engineer"
              sub="Demo identity · investigates, decides"
              icon="user"
              {...p}
            />
            <ANode
              id="frontend"
              label="React + Vite + TypeScript"
              sub="Typed API client · this app"
              icon="monitor"
              {...p}
            />
            <ANode
              id="screens"
              label="Overview · Tickets · Knowledge · Investigation · Audit"
              sub="Product screens"
              icon="command"
              {...p}
            />
          </Band>
          <BandLink down="Typed API client · JSON" up="Runs, evidence, drafts, proposals" />
          <Band n={2} title="API and application" sub="Validates, scopes, persists" tint="--steel">
            <ANode
              id="api"
              label="FastAPI endpoints"
              sub="Tickets · runs · actions · audit"
              icon="server"
              {...p}
            />
            <ANode
              id="validation"
              label="Request validation"
              sub="Strict Pydantic schemas"
              icon="shieldCheck"
              {...p}
            />
            <ANode
              id="identity"
              label="Demo identity and context"
              sub="Role and tenant resolved server-side"
              icon="user"
              {...p}
            />
            <ANode
              id="services"
              label="Tenant-scoped services"
              sub="Scope required on every query"
              icon="lock"
              {...p}
            />
            <ANode
              id="runs"
              label="Analysis run persistence"
              sub="Status, results, node timings"
              icon="history"
              {...p}
            />
          </Band>
          <BandLink down="Start a run with server-injected context" up="Typed run result" />
          <Band n={3} title="Agent orchestration" sub="Reasons and verifies" tint="--accent">
            <div className="lg-sup">
              <ANode
                id="supervisor"
                label="Supervisor (LLM)"
                sub="Supervisor mode only · off by default"
                icon="route"
                {...p}
              />
              <Arrow />
              <ANode
                id="policy_gate"
                label="Policy gate"
                sub="Code · validates every proposed route"
                icon="shield"
                {...p}
              />
            </div>
            <div className="lg-frame">
              <div className="lg-head">
                <button type="button" className="link-btn" onClick={() => open('langgraph')}>
                  LangGraph workflow
                </button>
                <span className="caption">typed state · fixed edges by default</span>
              </div>
              <div className="lg-flow">
                <Chip id="triage" label="Triage" sub="LLM" {...p} />
                <Arrow />
                <Chip id="evidence" label="Customer evidence" sub="code · opt. Evidence Agent" {...p} />
                <Arrow />
                <Chip id="knowledge" label="Hybrid RAG" sub="code · opt. Knowledge Agent" {...p} />
                <Arrow />
                <Chip id="diagnosis" label="Diagnosis" sub="LLM" {...p} />
                <Arrow />
                <Chip id="critic" label="Critic" sub="optional · off" {...p} />
                <Arrow />
                <Chip id="resolution" label="Resolution / Clarification" sub="LLM" {...p} />
                <Arrow />
                <Chip id="verifier" label="Grounding Verifier" sub="code" {...p} />
                <Arrow />
                <Chip id="finalizer" label="Finalizer" sub="code" {...p} />
              </div>
            </div>
          </Band>
          <BandLink
            down="Tenant-scoped reads and retrieval queries"
            up="Evidence items and ranked citations"
          />
          <Band n={4} title="Evidence and retrieval" sub="Finds what’s true and relevant" tint="--teal">
            <div className="cluster">
              <div className="cl-label">Customer evidence</div>
              <ANode
                id="context"
                label="Customer operational context"
                sub="Profile, connector, sync events, logs, related tickets, releases"
                icon="database"
                {...p}
              />
              <ANode
                id="tools"
                label="Six read-only tools"
                sub="For the optional Evidence Agent"
                icon="plug"
                {...p}
              />
            </div>
            <div className="cluster grow2">
              <div className="cl-label">Knowledge</div>
              <div className="lg-flow">
                <Chip id="ingest" label="Ingestion and chunking" {...p} />
                <Arrow />
                <Chip id="embed" label="BGE-small embeddings" {...p} />
                <Arrow />
                <Chip id="hybrid" label="Dense + BM25" {...p} />
                <Arrow />
                <Chip id="rrf" label="RRF fusion" {...p} />
                <Arrow />
                <Chip id="rerank" label="Cross-encoder rerank" {...p} />
                <Arrow />
                <Chip id="citations" label="Evidence citations" {...p} />
              </div>
            </div>
          </Band>
          <BandLink down="Tenant-filtered SQL and vector queries" up="Rows and chunks" />
          <Band n={5} title="Data and security" sub="Stores and isolates" tint="--llm">
            <ANode id="postgres" label="PostgreSQL" sub="System of record" icon="database" {...p} />
            <ANode id="pgvector" label="pgvector" sub="Chunk embeddings" icon="layers" {...p} />
            <ANode
              id="repos"
              label="Tenant-scoped repositories"
              sub="Tenant filter on every query"
              icon="lock"
              {...p}
            />
            <ANode id="history" label="Run history" sub="Written by the Finalizer" icon="history" {...p} />
            <ANode
              id="approvals"
              label="Approval records"
              sub="Status, reviewer, key"
              icon="listChecks"
              {...p}
            />
            <ANode id="audit" label="Audit events" sub="Append-only" icon="shieldCheck" {...p} />
            <ANode
              id="synthetic"
              label="Synthetic demo data"
              sub="2 tenants · seeded scenarios"
              icon="file"
              extra={<ClaimChip k="demo" />}
              {...p}
            />
          </Band>
        </div>
        <aside className="layers-side">
          <Band n={6} title="Human-controlled resolution" sub="Spans layers 1, 2 and 5" tint="--success">
            <div className="l6-flow">
              {l6.map(([id, label, sub, ic], i) => (
                <div key={id} style={{ display: 'contents' }}>
                  {i > 0 && <span className="v-arrow" aria-hidden="true" />}
                  <ANode id={id} label={label} sub={sub} icon={ic} {...p} />
                </div>
              ))}
            </div>
          </Band>
        </aside>
      </div>
      <div className="arch-notimpl" aria-label="Not implemented">
        <span className="caption">Not implemented in this repository</span>
        <ANode
          id="realauth"
          label="Production authentication"
          sub="Demo identity only"
          icon="lock"
          extra={<ClaimChip k="notimpl" />}
          {...p}
        />
        <ANode
          id="realcrm"
          label="Real CRM integration"
          sub="Actions are simulated"
          icon="plug"
          extra={<ClaimChip k="notimpl" />}
          {...p}
        />
        <ANode
          id="deploy"
          label="Deployment"
          sub="Runs locally only"
          icon="server"
          extra={<ClaimChip k="notimpl" />}
          {...p}
        />
      </div>
      <p className="arch-foot caption">
        <Icon name="info" size="xs" /> Runs locally as a portfolio MVP — there is no deployed instance, no
        production authentication and no real CRM connection.
      </p>
    </section>
  );
}

function Workflow({ open, sel }: { open: Open; sel: string | null }) {
  const [preview, setPreview] = useState(false);
  return (
    <section className="arch-sec" id="arch-workflow" aria-labelledby="h-workflow">
      <div className="arch-sec-head row-head">
        <div>
          <h2 id="h-workflow">Agent workflow — one ticket’s journey</h2>
          <p>Select any step to see what it receives, what it produces and what it can’t do.</p>
        </div>
        <div className="seg" role="group" aria-label="Configuration shown">
          <button type="button" aria-pressed={!preview} onClick={() => setPreview(false)}>
            Documented default
          </button>
          <button type="button" aria-pressed={preview} onClick={() => setPreview(true)}>
            With optional agents (preview)
          </button>
        </div>
      </div>
      <div className="wf-legend" aria-label="Legend">
        <span className="lg">
          <i className="lg-llm" />
          LLM worker
        </span>
        <span className="lg">
          <i className="lg-det" />
          Deterministic code
        </span>
        <span className="lg">
          <i className="lg-opt" />
          Optional · off by default
        </span>
        <span className="lg">
          <i className="lg-hum" />
          Human approval
        </span>
        <span className="lg-sep" />
        <span className="lg">
          <Icon name="target" size="xs" />
          Makes decisions
        </span>
        <span className="lg">
          <Icon name="shieldCheck" size="xs" />
          Validates or persists only
        </span>
      </div>
      <div className={`sup-card${preview ? ' on' : ''}`}>
        <span className="sup-ap">
          <Aperture rot={preview ? 60 : 0} active={preview} />
        </span>
        <div className="sup-text">
          <div className="row wrap" style={{ gap: '6px 10px' }}>
            <b>Supervisor</b>
            <span className="fn-tag">LLM router</span>
            {preview ? (
              <Badge tone="b-violet">Preview · supervisor mode</Badge>
            ) : (
              <Badge tone="b-steel">Not used · deterministic mode is the documented default</Badge>
            )}
          </div>
          <p>
            {preview ? (
              'In supervisor mode, the LLM proposes the next worker only at genuine choice points — where more than one worker is eligible. A hop with one eligible worker is a policy decision with no model call.'
            ) : (
              <>
                With <span className="mono">ORCHESTRATION_MODE=deterministic</span>, every hop below is a
                fixed code edge and no Supervisor LLM call is made.
              </>
            )}
          </p>
        </div>
        <div className="sup-chain">
          <ANode
            id="supervisor"
            label="Proposes"
            sub="LLM · choice points only"
            icon="route"
            open={open}
            selected={sel}
          />
          <Arrow />
          <ANode
            id="policy_gate"
            label="Policy gate"
            sub="Code · accepts or rejects"
            icon="shield"
            open={open}
            selected={sel}
          />
        </div>
      </div>
      <JourneyDiagram id="arch-journey" preview={preview} onSelect={open} selectedId={sel} />
      <p className="wf-note">
        <Icon name="info" size="xs" />
        <span>
          {preview ? (
            <>
              <b>Preview, not a configuration read from the server.</b> The Evidence Agent picks among six
              read-only tools, the Knowledge Agent may rewrite once and retry once, and the Critic may force
              one revision. None has a measured quality gain (see Evaluation).
            </>
          ) : (
            <>
              <b>Documented default.</b> LLM calls happen in Triage, Diagnosis and Resolution/Clarification.
              Customer evidence and retrieval are deterministic, and the Critic is not part of the graph.
            </>
          )}
        </span>
      </p>
      <details className="arch-notes">
        <summary>
          <Icon name="chevR" size="sm" className="chev" />
          Technical notes — routing in each mode
        </summary>
        <div className="notes-grid">
          <div>
            <b>Deterministic mode (default)</b>
            <p>
              LangGraph edges are fixed: validate_and_classify → fetch_customer_context → retrieve_knowledge →
              diagnose_issue → draft_resolution or draft_clarification → verify_evidence_references →
              finalize_analysis. The branch to clarification follows the diagnosis status in code.
            </p>
          </div>
          <div>
            <b>Supervisor mode</b>
            <p>
              At a genuine choice point the Supervisor LLM proposes a worker; the policy gate checks the
              allowlist, worker-step and token budgets, no repeated steps and the mandatory evidence →
              diagnosis → verification path. Each decision is recorded in the run’s agentic trace.
            </p>
          </div>
          <div>
            <b>Typed outputs</b>
            <p>
              Every LLM worker returns a validated Pydantic structure. Invalid output gets a bounded repair or
              retry, otherwise the run ends in a safe, recorded failure state.
            </p>
          </div>
        </div>
      </details>
    </section>
  );
}

const EV_EDGES: FlowEdge[] = [
  ['c1', 'scope', 'teal'],
  ['scope', 'toolsel', 'teal'],
  ['toolsel', 'exec', 'teal'],
  ['exec', 'redact', 'teal'],
  ['redact', 'eitems', 'teal'],
  ['ingest', 'chunk', 'blue'],
  ['chunk', 'embed', 'blue'],
  ['embed', 'filter', 'muted'],
  ['filter', 'hybrid', 'blue'],
  ['hybrid', 'rrf', 'blue'],
  ['rrf', 'rerank', 'blue'],
  ['rerank', 'kitems', 'blue'],
  ['eitems', 'ledger', 'teal', 'wide'],
  ['kitems', 'ledger', 'blue', 'wide'],
  ['ledger', 'mdiag', 'main'],
  ['mdiag', 'mverify', 'code'],
];

function PNode({
  id,
  fid,
  label,
  sub,
  icon,
  cls = '',
  open,
  sel,
}: {
  id: string;
  fid?: string;
  label: string;
  sub: ReactNode;
  icon: IconName;
  cls?: string;
  open: Open;
  sel: string | null;
}) {
  const kind = ARCH[id]?.kind ?? 'det';
  return (
    <button
      type="button"
      className={`pnode ${cls} k-${kind}${sel === id ? ' sel' : ''}`.replace(/\s+/g, ' ')}
      data-fid={fid ?? id}
      onClick={() => open(id)}
    >
      <span className="an-ico">
        <Icon name={icon} size="sm" />
      </span>
      <span className="an-text">
        <b>{label}</b>
        <small>{sub}</small>
      </span>
    </button>
  );
}

function Evidence({ open, sel }: { open: Open; sel: string | null }) {
  const flowRef = useRef<HTMLDivElement>(null);
  useFlowEdges(flowRef, EV_EDGES, { narrow: 640 });
  const p = { open, sel };
  return (
    <section className="arch-sec" id="arch-evidence" aria-labelledby="h-evidence">
      <div className="arch-sec-head">
        <h2 id="h-evidence">How evidence and RAG work</h2>
        <p>
          Two independent sources of evidence meet in one ledger. Customer data comes only from structured,
          tenant-scoped reads — never from vector search.
        </p>
      </div>
      <div className="flow evflow" ref={flowRef}>
        <div className="ev-col">
          <div className="ev-col-head">
            <span className="cite e" style={{ cursor: 'default' }}>
              E
            </span>
            Customer evidence path
          </div>
          <PNode
            id="intake"
            fid="c1"
            label="Ticket"
            sub="Belongs to exactly one tenant"
            icon="inbox"
            cls="k-input"
            {...p}
          />
          <PNode
            id="scope"
            label="Tenant and customer scope"
            sub="Injected by the server"
            icon="lock"
            {...p}
          />
          <PNode
            id="toolsel"
            label="Read selection"
            cls="split"
            sub={
              <>
                <span className="sp-on">Default: fixed in code</span>
                <span className="sp-off">Optional: Evidence Agent picks tools</span>
              </>
            }
            icon="listChecks"
            {...p}
          />
          <PNode
            id="exec"
            label="Validated read-only execution"
            sub="Schema-checked · tenant-scoped"
            icon="shieldCheck"
            {...p}
          />
          <PNode id="redact" label="Redaction" sub="Secrets and PII masked" icon="eyeOff" {...p} />
          <PNode
            id="citations"
            fid="eitems"
            label="Customer evidence E1…En"
            sub="Facts about this customer"
            icon="database"
            cls="end-e"
            {...p}
          />
          <span className="ev-to">
            <Icon name="arrowD" size="xs" />
            Into the evidence ledger
          </span>
        </div>
        <div className="ev-col">
          <div className="ev-col-head">
            <span className="cite k" style={{ cursor: 'default' }}>
              K
            </span>
            Knowledge path
          </div>
          <div className="ev-phase">Ingestion · ahead of time</div>
          <PNode
            id="ingest"
            label="Documents"
            sub="Runbooks, policies, release notes, FAQs"
            icon="file"
            {...p}
          />
          <PNode
            id="ingest"
            fid="chunk"
            label="Structure-aware chunking"
            sub="Metadata + SHA-256 de-duplication"
            icon="layers"
            {...p}
          />
          <PNode
            id="embed"
            label="BGE-small embeddings"
            sub="384-dim, stored in pgvector"
            icon="cpu"
            {...p}
          />
          <div className="ev-phase">Query time · per analysis</div>
          <PNode
            id="filter"
            label="Eligibility filter"
            sub="Tenant, version, effective date"
            icon="filter"
            {...p}
          />
          <PNode
            id="hybrid"
            label="Dense search + BM25"
            sub="Two independent rankings (top 12 each)"
            icon="search"
            {...p}
          />
          <PNode id="rrf" label="RRF fusion" sub="Σ 1 / (60 + rank)" icon="shuffle" {...p} />
          <PNode
            id="rerank"
            label="Cross-encoder rerank"
            sub="Top results become citations"
            icon="gauge"
            {...p}
          />
          <PNode
            id="citations"
            fid="kitems"
            label="Ranked citations K1…Kn"
            sub="What the knowledge says"
            icon="book"
            cls="end-k"
            {...p}
          />
          <span className="ev-to">
            <Icon name="arrowD" size="xs" />
            Into the evidence ledger
          </span>
        </div>
        <div className="ev-merge">
          <PNode
            id="ledger"
            label="Evidence ledger"
            sub="Every E and K item, with stable IDs"
            icon="listChecks"
            {...p}
          />
          <PNode
            id="diagnosis"
            fid="mdiag"
            label="Diagnosis Agent"
            sub="Cites both kinds of evidence"
            icon="target"
            {...p}
          />
          <PNode
            id="verifier"
            fid="mverify"
            label="Grounding Verifier"
            sub="Rejects any ID outside the run"
            icon="shieldCheck"
            {...p}
          />
        </div>
      </div>
      <div className="why">
        <div className="why-card">
          <span className="wc-ico" style={{ ['--c' as string]: 'var(--teal)' }}>
            <Icon name="database" />
          </span>
          <b>Customer data says what happened</b>
          <p>Statuses, errors and timings from this customer’s own records — the facts.</p>
        </div>
        <div className="why-card">
          <span className="wc-ico" style={{ ['--c' as string]: 'var(--blue)' }}>
            <Icon name="book" />
          </span>
          <b>Knowledge says what it means</b>
          <p>Runbooks, policies and release notes explain the cause and the safe fix.</p>
        </div>
        <div className="why-card">
          <span className="wc-ico" style={{ ['--c' as string]: 'var(--accent)' }}>
            <Icon name="shieldCheck" />
          </span>
          <b>A confirmed fact needs customer evidence</b>
          <p>
            Facts and hypotheses carry evidence IDs; documentation alone can support a hypothesis but cannot
            confirm what happened to the account, and the verifier rejects any ID that isn’t in the run.
          </p>
        </div>
      </div>
      <div className="worked pane">
        <div className="wk-label">
          <span className="caption">Illustration of the evidence rule</span>
          <Badge tone="b-dashed" icon="info">
            Illustrative — not data from a run
          </Badge>
        </div>
        <div className="wk-eq">
          <div className="wk-term e">
            <span className="cite e" style={{ cursor: 'default' }}>
              <Icon name="database" />E
            </span>
            <span>
              A customer record shows the connector is <b>auth_expired</b> with{' '}
              <span className="mono">invalid_grant</span> sync errors
            </span>
          </div>
          <span className="wk-op">+</span>
          <div className="wk-term k">
            <span className="cite k" style={{ cursor: 'default' }}>
              <Icon name="file" />K
            </span>
            <span>
              A runbook says <span className="mono">invalid_grant</span> means the connection{' '}
              <b>must be reauthorised</b>
            </span>
          </div>
          <span className="wk-op">
            <Icon name="arrowR" />
          </span>
          <div className="wk-term out">
            <Badge tone="b-ok" icon="target">
              Diagnosis
            </Badge>
            <span>
              An expired credential, confirmed by the customer record and explained by the runbook — each
              claim cites its IDs.
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

function Trust() {
  const rows: [IconName, string, string, string[]][] = [
    [
      'cpu',
      'Classifications, diagnoses and drafts',
      'Triage, Diagnosis, Resolution',
      [
        'Typed schema validation',
        'Bounded repair or safe failure',
        'Secret and PII masking at the prompt boundary',
      ],
    ],
    [
      'link',
      'Citations in diagnoses and drafts',
      'Diagnosis, Resolution',
      [
        'Evidence ID validation against this run',
        'Grounding Verifier downgrades or withholds',
        'Tenant-visibility and eligibility checks',
      ],
    ],
    [
      'plug',
      'Tool requests',
      'Optional Evidence Agent',
      [
        'Six-tool allowlist',
        'Argument schema validation',
        'Server-injected tenant and customer',
        'Read-only, redacted results',
        'Deterministic fallback',
      ],
    ],
    [
      'route',
      'Route proposals',
      'Optional Supervisor',
      [
        'Policy gate and route allowlist',
        'Worker-step and token budgets',
        'Required evidence → diagnosis → verification path',
      ],
    ],
    [
      'zap',
      'Proposed actions',
      'Resolution Agent',
      [
        'Human approval first',
        'Server re-checks role, tenant, run state and policy',
        'Idempotency key',
        'Append-only audit',
      ],
    ],
  ];
  return (
    <section className="arch-sec" id="arch-trust" aria-labelledby="h-trust">
      <div className="arch-sec-head">
        <h2 id="h-trust">Trust boundaries</h2>
        <p>
          Models only ever propose. Everything with authority — scope, tool access, citations, routes and
          actions — is enforced in code on the other side of this boundary.
        </p>
      </div>
      <div className="trust pane">
        <div className="tr-head m">
          <Icon name="cpu" size="sm" />
          What models propose
        </div>
        <div className="tr-head w" aria-hidden="true" />
        <div className="tr-head c">
          <Icon name="lock" size="sm" />
          What code enforces
        </div>
        {rows.map(([ic, what, who, ctrls]) => (
          <div key={what} style={{ display: 'contents' }}>
            <div className="tr-m">
              <span className="tr-ico">
                <Icon name={ic} size="sm" />
              </span>
              <span>
                <b>{what}</b>
                <small>{who}</small>
              </span>
            </div>
            <div className="tr-w">
              <span>
                <Icon name="shield" size="sm" />
              </span>
            </div>
            <div className="tr-c">
              {ctrls.map((c) => (
                <span className="tr-ctl" key={c}>
                  <Icon name="check" size="xs" />
                  {c}
                </span>
              ))}
            </div>
          </div>
        ))}
        <div className="tr-always">
          <b>
            <Icon name="lock" size="sm" />
            Always on, whatever the configuration
          </b>
          <span>Tenant and role resolved by the server</span>
          <span>Tenant filters on every SQL and retrieval query</span>
          <span>Provider keys stay on the server</span>
          <span>Synthetic data only</span>
        </div>
      </div>
    </section>
  );
}

function Config({ open }: { open: Open }) {
  const pill = (on: boolean) =>
    on ? (
      <Badge tone="b-ok" icon="checkCircle">
        Active
      </Badge>
    ) : (
      <Badge tone="b-violet" icon="minus">
        Off · optional
      </Badge>
    );
  const rows: [string, ReactNode, ReactNode, string | null][] = [
    [
      'Orchestration mode',
      <Badge tone="b-run" icon="route" key="o">
        deterministic
      </Badge>,
      <>
        <span className="mono">ORCHESTRATION_MODE=deterministic</span>. In{' '}
        <span className="mono">supervisor</span> mode an LLM proposes the next worker at genuine choice
        points, and the policy gate validates each proposal.
      </>,
      'supervisor',
    ],
    [
      'Triage, Diagnosis and Resolution agents',
      pill(true),
      'The core LLM workers. They run in every analysis.',
      'triage',
    ],
    [
      'Evidence Agent',
      pill(false),
      <>
        <span className="mono">EVIDENCE_AGENT_ENABLED=false</span>. When on: an LLM selects among the six
        read-only tools in bounded rounds, with a deterministic fallback.
      </>,
      'evidence_agent',
    ],
    [
      'Knowledge Agent',
      pill(false),
      <>
        <span className="mono">KNOWLEDGE_AGENT_ENABLED=false</span>. When on: one query rewrite and one extra
        retrieval attempt when retrieval is weak. Phase 2 held-out: no gain.
      </>,
      'knowledge_agent',
    ],
    [
      'Critic',
      pill(false),
      <>
        <span className="mono">CRITIC_ENABLED=false</span>. When on: challenges the diagnosis, with at most
        one revision. P4.3: inconclusive.
      </>,
      'critic',
    ],
    [
      'LLM provider',
      <Badge tone="b-outline" key="g">
        Groq · server-side
      </Badge>,
      <>
        Model ID is set in server configuration and not hardcoded here; each run records{' '}
        <span className="mono">diagnostics.model_name</span>. An optional Gemini fallback provider exists
        server-side (opt-in).
      </>,
      null,
    ],
    [
      'Retrieval stack',
      pill(true),
      'BAAI/bge-small-en-v1.5 embeddings · dense (pgvector) + BM25 → RRF (k = 60) → cross-encoder/ms-marco-MiniLM-L-6-v2 rerank · top 5 chunks.',
      'knowledge',
    ],
  ];
  return (
    <section className="arch-sec" id="arch-config" aria-labelledby="h-config">
      <div className="arch-sec-head">
        <h2 id="h-config">Documented default configuration</h2>
        <p>
          What the backend runs by default, and what would change if an optional capability were turned on.
        </p>
      </div>
      <Callout tone="warn" icon="info" className="cfg-callout">
        <b>
          Documented defaults from backend/app/core/config.py — the running server’s configuration is not
          exposed by the API, so this page cannot confirm it.
        </b>{' '}
        Each run’s Technical details show what actually ran.
      </Callout>
      <div className="cfg pane">
        {rows.map(([k, v, d, id]) => (
          <div className="cfg-row" key={k}>
            <span className="cfg-k">
              {id ? (
                <button type="button" className="link-btn" onClick={() => open(id)}>
                  {k}
                </button>
              ) : (
                k
              )}
            </span>
            <span className="cfg-v">{v}</span>
            <span className="cfg-d">{d}</span>
          </div>
        ))}
        <div className="cfg-foot caption">
          <Icon name="lock" size="xs" /> Read-only. Configuration lives on the server; the browser can’t
          change it.
        </div>
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ detail drawer
function glyphFor(id: string): string {
  const a = ARCH[id];
  if (!a) return '?';
  return (
    a.glyph ??
    a.name
      .split(/\s+/)
      .map((w) => w[0] ?? '')
      .join('')
      .slice(0, 2)
      .toUpperCase()
  );
}

function DetailList({
  title,
  items,
  icon,
  never,
}: {
  title: string;
  items?: string[];
  icon: IconName;
  never?: boolean;
}) {
  if (!items || !items.length) return null;
  return (
    <div className={`ad-sec${never ? ' never' : ''}`}>
      <h3>{title}</h3>
      <ul>
        {items.map((x) => (
          <li key={x}>
            <Icon name={icon} size="xs" />
            <span>{x}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function ArchDetail({ id }: { id: string }) {
  const a = ARCH[id];
  if (!a) return null;
  const pill = a.def ? DEF_PILL[a.def] : null;
  return (
    <>
      <div className="ad-badges">
        <Badge tone="b-outline">{KIND_LABEL[a.kind]}</Badge>
        {pill && (
          <Badge tone={pill[0]} icon={pill[1]}>
            {pill[2]}
          </Badge>
        )}
      </div>
      <p className="ad-what">{a.what}</p>
      {(a.input || a.output) && (
        <div className="ad-io">
          <DetailList title="Input" items={a.input} icon="arrowR" />
          <DetailList title="Output" items={a.output} icon="arrowR" />
        </div>
      )}
      {a.list && (
        <div className="ad-sec">
          <h3>Tools</h3>
          <ul className="ad-tools">
            {a.list.map(([n, desc]) => (
              <li key={n}>
                <span className="tool-name">{n}</span>
                <span className="caption">{desc}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      {a.tech && (
        <div className="ad-sec">
          <h3>Technology</h3>
          <div className="row wrap" style={{ gap: 6 }}>
            {a.tech.map((t) => (
              <span className="scope-chip" key={t}>
                {t}
              </span>
            ))}
          </div>
        </div>
      )}
      <DetailList title="Not allowed to" items={a.never} icon="ban" never />
      {a.note && (
        <Callout className="ad-note" icon="info">
          {a.note}
        </Callout>
      )}
      {a.eval && (
        <Callout tone="warn" className="ad-note">
          <b>Evaluation.</b> {a.eval}
        </Callout>
      )}
      {a.demo && (
        <div className="ad-demo caption">
          <Icon name="scan" size="xs" /> In this app: {a.demo}
        </div>
      )}
    </>
  );
}

// ------------------------------------------------------------------ page
const SECTIONS: [string, string][] = [
  ['arch-platform', 'Platform'],
  ['arch-workflow', 'Agent workflow'],
  ['arch-evidence', 'Evidence and RAG'],
  ['arch-trust', 'Trust boundaries'],
  ['arch-config', 'Configuration'],
];

export default function ArchitecturePage() {
  const navigate = useNavigate();
  const [detail, setDetail] = useState<string | null>(null);
  const open: Open = (id) => {
    if (ARCH[id]) setDetail(id);
  };
  const goto = (id: string) => {
    document
      .getElementById(id)
      ?.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' });
  };

  const a = detail ? ARCH[detail] : undefined;
  const stepIdx = detail ? FLOW_ORDER.indexOf(detail as (typeof FLOW_ORDER)[number]) : -1;
  const prev = stepIdx > 0 ? FLOW_ORDER[stepIdx - 1] : undefined;
  const next = stepIdx >= 0 && stepIdx < FLOW_ORDER.length - 1 ? FLOW_ORDER[stepIdx + 1] : undefined;

  return (
    <div className="page scroll view-enter arch" id="arch-page">
      <div className="page-head">
        <div>
          <h1 className="page-title">How SupportLens works</h1>
          <p className="page-sub">
            An evidence-grounded copilot for technical support tickets. LLM workers read the evidence and
            draft; deterministic code controls scope, verifies every citation and gates every action behind a
            human.
          </p>
        </div>
        <div className="page-actions">
          <button type="button" className="btn" onClick={() => navigate('/tickets')}>
            <Icon name="scan" />
            See it on a ticket
          </button>
        </div>
      </div>
      <Tour />
      <div className="claim-legend">
        <span className="caption">Labels on this page</span>
        <ClaimChip k="on" />
        <ClaimChip k="off" />
        <ClaimChip k="mode" />
        <ClaimChip k="demo" />
        <ClaimChip k="notimpl" />
        <span className="caption grow" style={{ textAlign: 'right' }}>
          Evaluation results and their scope are on the{' '}
          <button type="button" className="link-btn" onClick={() => navigate('/evaluation')}>
            Evaluation
          </button>{' '}
          page.
        </span>
      </div>
      <nav className="arch-nav" aria-label="Architecture sections">
        {SECTIONS.map(([id, l]) => (
          <button type="button" className="chip" key={id} onClick={() => goto(id)}>
            {l}
          </button>
        ))}
      </nav>
      <Platform open={open} sel={detail} />
      <Workflow open={open} sel={detail} />
      <Evidence open={open} sel={detail} />
      <Trust />
      <Config open={open} />

      <Drawer
        open={Boolean(a)}
        label={a ? `${a.name} details` : 'Component details'}
        onClose={() => setDetail(null)}
        title={
          a && detail ? (
            <>
              <span className={`ad-glyph k-${a.kind}`}>{glyphFor(detail)}</span>
              <div className="grow" style={{ minWidth: 0 }}>
                <div style={{ font: '600 14.5px/19px var(--font-ui)' }} className="ellipsis">
                  {a.name}
                </div>
                {stepIdx >= 0 && (
                  <div className="caption">
                    Step {stepIdx + 1} of {FLOW_ORDER.length} in the ticket journey
                  </div>
                )}
              </div>
            </>
          ) : undefined
        }
        footer={
          <>
            {stepIdx >= 0 && (
              <>
                <button
                  type="button"
                  className="btn sm"
                  disabled={!prev}
                  onClick={() => prev && setDetail(prev)}
                >
                  <Icon name="chevL" size="sm" />
                  Previous step
                </button>
                <button
                  type="button"
                  className="btn sm"
                  disabled={!next}
                  onClick={() => next && setDetail(next)}
                >
                  Next step
                  <Icon name="chevR" size="sm" />
                </button>
              </>
            )}
            <span className="grow" />
            <button
              type="button"
              className="btn sm"
              onClick={() => setDetail(null)}
              data-autofocus={stepIdx < 0 ? true : undefined}
            >
              Done
            </button>
          </>
        }
      >
        {detail && <ArchDetail id={detail} />}
      </Drawer>
    </div>
  );
}
