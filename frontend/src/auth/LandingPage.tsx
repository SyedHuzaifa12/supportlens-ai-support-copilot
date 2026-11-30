import { BrandMark } from '../components/brand';
import { Icon } from '../components/Icon';
import { useAuth } from './authContext';
import { SignInPanel } from './SignInPanel';

/**
 * Public entry: a one-click anonymous (read-only) demo session, or sign-in with a permanent account for
 * customer workspaces. States plainly what each is and is not.
 */
export function LandingPage() {
  const { status, error, busy, signInDemo } = useAuth();
  const misconfigured = status === 'misconfigured';
  const loading = status === 'loading';
  return (
    <main className="landing" aria-labelledby="landing-title">
      <div className="landing-card">
        <div className="landing-brand">
          <BrandMark />
        </div>
        <h1 id="landing-title" className="landing-title">
          SupportLens
        </h1>
        <p className="landing-lead">
          Evidence-grounded investigation copilot for customer-support integration tickets: hybrid retrieval,
          a LangGraph multi-agent workflow, grounding verification and human-approved actions.
        </p>
        <button
          type="button"
          className="btn primary landing-cta"
          onClick={() => void signInDemo()}
          disabled={busy || loading || misconfigured}
        >
          <Icon name={busy || loading ? 'loader' : 'play'} className={busy || loading ? 'spin' : ''} />
          {loading ? 'Checking session…' : busy ? 'Starting demo…' : 'Launch demo'}
        </button>
        {error && (
          <div className={`callout ${misconfigured ? 'bad' : 'warn'}`} role="alert">
            <Icon name={misconfigured ? 'xCircle' : 'alert'} />
            <div>{error}</div>
          </div>
        )}
        <SignInPanel />
        <ul className="landing-facts">
          <li>
            <Icon name="shield" size="sm" />
            <span>
              <b>Synthetic data only.</b> Every customer, ticket and document is fabricated demo content.
            </span>
          </li>
          <li>
            <Icon name="eye" size="sm" />
            <span>
              <b>Read-only public demo.</b> Browse real persisted investigations — diagnosis, citations,
              verification, retrieval scores and audit trails. Starting analyses and approving actions are
              disabled for public visitors.
            </span>
          </li>
          <li>
            <Icon name="user" size="sm" />
            <span>
              <b>Anonymous session.</b> “Launch demo” creates a temporary anonymous sign-in; no email or
              personal data is requested.
            </span>
          </li>
        </ul>
        <p className="caption landing-foot">
          Workspaces hold your own tickets and documents, isolated from every other organization and from the
          demo. A new account starts with read-only demo access until it creates a workspace or accepts an
          invitation.
        </p>
      </div>
    </main>
  );
}

export function AuthSplash() {
  return (
    <main className="landing" aria-busy="true">
      <div className="landing-card">
        <Icon name="loader" className="spin" />
        <p className="caption">Checking your session…</p>
      </div>
    </main>
  );
}
