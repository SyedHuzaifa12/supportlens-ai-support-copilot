/**
 * Evaluation — a transparent, dated snapshot of verified results (see evalContent.ts for every number and
 * its source). Static report content, not live operational data.
 */
import { useNavigate } from 'react-router-dom';
import { Icon } from '../../components/Icon';
import { Badge, Callout } from '../../components/ui';
import { SafeText } from '../../lib/SafeText';
import {
  BENCH_GROUPS,
  DESIGN_NOTES,
  NOT_CLAIMED,
  OPTIONAL_AGENTS,
  RESULT_KIND,
  SNAPSHOT_DATE,
  SOURCES,
  type BenchTile,
} from './evalContent';
import '../../styles/architecture-extras.css';

function Tile({ t }: { t: BenchTile }) {
  const [tone, icon, label] = RESULT_KIND[t.kind];
  const cls =
    t.kind === 'inconclusive'
      ? ' inconc'
      : t.kind === 'failed'
        ? ' failed'
        : t.kind === 'notex'
          ? ' notex'
          : '';
  return (
    <div className={`metric${cls}`}>
      <span className="row wrap" style={{ gap: 6, justifyContent: 'space-between' }}>
        <span className="m-label">{t.label}</span>
        <Badge tone={tone} icon={icon}>
          {label}
        </Badge>
      </span>
      <span className="m-value num">
        {t.value}
        {t.sub && <small>{t.sub}</small>}
      </span>
      <span className="m-scope">
        <b>{t.n}</b> · {t.scope}
      </span>
      <span className="m-source" title="Source in this repository">
        <Icon name="file" size="xs" /> {t.source}
      </span>
    </div>
  );
}

export default function EvaluationPage() {
  const navigate = useNavigate();
  return (
    <div className="page scroll view-enter">
      <div className="page-head">
        <div>
          <h1 className="page-title">Evaluation</h1>
          <p className="page-sub">
            What has been measured, and how. Each result says whether it’s an offline evaluation, a recorded
            test, a mocked evaluation, a small live sample, inconclusive or failed. None of these are customer
            outcomes, adoption figures or SLAs.
          </p>
        </div>
        <div className="page-actions">
          <button type="button" className="btn ghost" onClick={() => navigate('/architecture')}>
            <Icon name="network" />
            How SupportLens works
          </button>
        </div>
      </div>

      <div className="eval-snapshot">
        <Badge tone="b-outline" icon="history">
          Report snapshot · {SNAPSHOT_DATE}
        </Badge>
        <span className="caption">
          Static figures copied from the project’s reports — not live operational data. Live run data from
          this backend appears on{' '}
          <button type="button" className="link-btn" onClick={() => navigate('/overview')}>
            Overview
          </button>{' '}
          and in each ticket’s investigation.
        </span>
      </div>

      {BENCH_GROUPS.map((g, i) => (
        <div key={g.id}>
          <h2 className="section-label" style={i === 0 ? { marginTop: 0 } : undefined}>
            {g.title} <small>{g.caption}</small>
          </h2>
          <section className="pane" aria-label={g.title}>
            <div className="bench-strip">
              {g.tiles.map((t) => (
                <Tile key={t.key} t={t} />
              ))}
            </div>
          </section>
        </div>
      ))}

      <Callout tone="warn" className="eval-callout">
        <b>No optional agent is a proven improvement.</b> The Critic’s live comparison (P4.3) was
        inconclusive, the Knowledge Agent showed no gain on the Phase 2 held-out queries, and the Supervisor
        was evaluated with a mocked provider only. All stay off by default, and nothing in this app claims
        they improve quality.
      </Callout>

      <h2 className="section-label">
        Where the optional agents stand{' '}
        <small>Documented defaults; the running server’s flags are not exposed by the API</small>
      </h2>
      <section className="pane">
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Capability</th>
                <th>Flag</th>
                <th>Default</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {OPTIONAL_AGENTS.map(([name, flag, def, status]) => (
                <tr key={name}>
                  <td style={{ whiteSpace: 'nowrap' }}>{name}</td>
                  <td>
                    <span className="mono">{flag}</span>
                  </td>
                  <td>
                    <span className="mono">{def}</span>
                  </td>
                  <td>{status}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="pane-foot caption">
          <Icon name="file" size="xs" /> docs/12_PROJECT_COMPLETION_REPORT.md §6
        </div>
      </section>

      <h2 className="section-label">
        Evaluation design and limitations <small>Read these before quoting any number above</small>
      </h2>
      <section className="pane eval-list">
        {DESIGN_NOTES.map((n) => (
          <div className="eval-row" key={n.title}>
            <b>{n.title}</b>
            <div className="muted">
              {n.body.map((p) => (
                <p key={p}>
                  <SafeText text={p} />
                </p>
              ))}
              <div className="caption mono" style={{ marginTop: 4 }}>
                {n.source}
              </div>
            </div>
          </div>
        ))}
      </section>

      <h2 className="section-label">
        Not exercised / not claimed <small>Deliberately absent from this project’s claims</small>
      </h2>
      <section className="pane">
        <div className="pane-body">
          <ul style={{ display: 'grid', gap: 8 }}>
            {NOT_CLAIMED.map((c) => (
              <li key={c} className="row" style={{ alignItems: 'flex-start', font: 'var(--t-body-sm)' }}>
                <span style={{ color: 'var(--text-3)', marginTop: 2 }}>
                  <Icon name="minus" size="xs" />
                </span>
                <span>{c}</span>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <h2 className="section-label">Sources</h2>
      <section className="pane">
        <div className="eval-sources">
          {SOURCES.map((s) => (
            <code key={s}>{s}</code>
          ))}
        </div>
      </section>
    </div>
  );
}
