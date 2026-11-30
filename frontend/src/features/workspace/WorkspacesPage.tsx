import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { createOrganization, deleteAccount, listOrganizations } from '../../api/saas';
import { describeError } from '../../api/client';
import { useAuth } from '../../auth/authContext';
import { Icon } from '../../components/Icon';
import { Badge, Callout, Empty, ErrorState, SkeletonBlock } from '../../components/ui';
import { useToast } from '../../components/toastContext';
import { qk, useApiQuery } from '../../hooks/useApiQuery';
import { setWorkspace, useWorkspaceId } from '../../workspace/workspace';

/** Workspaces of the signed-in permanent account: select one, create one, or stay in the read-only demo. */
export default function WorkspacesPage() {
  const auth = useAuth();
  const current = useWorkspaceId();
  const navigate = useNavigate();
  const toast = useToast();
  const orgs = useApiQuery(auth.isAnonymous ? null : qk.organizations, (s) => listOrganizations(s));
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);

  const create = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      const org = await createOrganization(name.trim());
      setWorkspace(org.organization_id);
      toast('Workspace created', `${org.name} is ready. You are its owner.`, 'ok');
      navigate('/tickets');
    } catch (err) {
      toast('Could not create the workspace', describeError(err), 'bad');
    } finally {
      setBusy(false);
    }
  };

  const select = (id: string | null) => {
    setWorkspace(id);
    navigate('/overview');
  };

  return (
    <div className="page scroll view-enter">
      <div className="page-head">
        <div>
          <h1 className="page-title">Workspaces</h1>
          <p className="page-sub">
            Each workspace holds its own tickets, documents, integrations and audit trail. The server checks
            your membership on every request; switching here only chooses which one you are looking at.
          </p>
        </div>
      </div>
      <div className="saas-stack">
        {auth.isAnonymous ? (
          <ConvertAnonymous />
        ) : orgs.status === 'loading' ? (
          <SkeletonBlock lines={3} />
        ) : orgs.status === 'error' ? (
          <ErrorState error={orgs.error} onRetry={orgs.refetch} what="your workspaces" />
        ) : (
          <>
            <div className="saas-grid">
              <article className="ws-card" aria-current={current === null}>
                <h3>Demo workspace</h3>
                <p className="caption">Synthetic data, read-only. Always available.</p>
                <Badge tone="b-info">read-only</Badge>
                <button
                  type="button"
                  className="btn sm"
                  onClick={() => select(null)}
                  disabled={current === null}
                >
                  {current === null ? 'Selected' : 'Open demo'}
                </button>
              </article>
              {orgs.data?.organizations.map((o) => (
                <article
                  key={o.organization_id}
                  className="ws-card"
                  aria-current={current === o.organization_id}
                >
                  <h3>{o.name}</h3>
                  <p className="caption mono">{o.slug}</p>
                  <div className="row">
                    <Badge tone="b-teal">{o.role}</Badge>
                    <Badge tone="b-outline">{o.plan}</Badge>
                  </div>
                  <button
                    type="button"
                    className="btn sm primary"
                    onClick={() => select(o.organization_id)}
                    disabled={current === o.organization_id}
                  >
                    {current === o.organization_id ? 'Selected' : 'Open'}
                  </button>
                </article>
              ))}
            </div>
            {orgs.data && orgs.data.organizations.length === 0 && (
              <Empty title="No workspaces yet" icon="building">
                Create one below, or open an invitation link from a teammate.
              </Empty>
            )}
            <section className="pane">
              <div className="pane-head">
                <span className="pane-title">Create a workspace</span>
              </div>
              <form className="pane-body form-grid" onSubmit={(e) => void create(e)}>
                <div className="field">
                  <label htmlFor="ws-name">Name</label>
                  <input
                    id="ws-name"
                    className="text-input"
                    minLength={2}
                    maxLength={120}
                    required
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Acme Support"
                  />
                </div>
                <button
                  type="submit"
                  className="btn primary"
                  disabled={busy || name.trim().length < 2 || orgs.data?.can_create === false}
                >
                  <Icon name="building" />
                  Create workspace
                </button>
                {orgs.data?.can_create === false && (
                  <Callout tone="warn">
                    You have created the maximum of {orgs.data.max_organizations} workspaces for one account.
                  </Callout>
                )}
              </form>
            </section>
            <DeleteAccount />
          </>
        )}
      </div>
    </div>
  );
}

function ConvertAnonymous() {
  const auth = useAuth();
  const [email, setEmail] = useState('');
  const [code, setCode] = useState('');
  const [sent, setSent] = useState(false);
  return (
    <section className="pane">
      <div className="pane-head">
        <span className="pane-title">Save this demo session as an account</span>
      </div>
      <div className="pane-body saas-stack">
        <p className="caption">
          You are using an anonymous demo session. Add your email to keep it as a permanent account. A
          permanent account still only sees the read-only demo until it creates a workspace or accepts an
          invitation.
        </p>
        {!sent ? (
          <form
            className="form-grid"
            onSubmit={(e) => {
              e.preventDefault();
              void auth.convertAnonymous(email.trim()).then((ok) => setSent(ok));
            }}
          >
            <div className="field">
              <label htmlFor="conv-email">Email</label>
              <input
                id="conv-email"
                type="email"
                className="text-input"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>
            <button type="submit" className="btn" disabled={auth.busy}>
              Send confirmation code
            </button>
          </form>
        ) : (
          <form
            className="form-grid"
            onSubmit={(e) => {
              e.preventDefault();
              void auth.confirmConversion(email.trim(), code.trim());
            }}
          >
            <div className="field">
              <label htmlFor="conv-code">Code sent to {email}</label>
              <input
                id="conv-code"
                className="text-input mono"
                required
                value={code}
                onChange={(e) => setCode(e.target.value)}
              />
            </div>
            <button type="submit" className="btn primary" disabled={auth.busy}>
              Confirm
            </button>
          </form>
        )}
        {auth.error && <Callout tone="warn">{auth.error}</Callout>}
      </div>
    </section>
  );
}

function DeleteAccount() {
  const auth = useAuth();
  const toast = useToast();
  const [confirm, setConfirm] = useState('');
  const [busy, setBusy] = useState(false);
  const run = async () => {
    setBusy(true);
    try {
      const report = await deleteAccount();
      toast(
        'Account deleted',
        report.identity_provider === 'deleted'
          ? 'Your account and sign-in were removed.'
          : 'Your SupportLens data was removed. The sign-in record is removed by the operator.',
        'ok',
      );
      setWorkspace(null);
      await auth.signOut();
    } catch (err) {
      toast('Could not delete the account', describeError(err), 'bad');
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="pane">
      <div className="pane-head">
        <span className="pane-title">Delete my account</span>
      </div>
      <div className="pane-body form-grid">
        <p className="caption">
          Removes your memberships and personal data. Workspaces keep their audit history with your actions
          shown as a deleted user. If you are a workspace’s last owner, make someone else an owner (or delete
          the workspace) first.
        </p>
        <div className="field">
          <label htmlFor="del-acct">Type DELETE MY ACCOUNT</label>
          <input
            id="del-acct"
            className="text-input"
            value={confirm}
            onChange={(e) => setConfirm(e.target.value)}
          />
        </div>
        <button
          type="button"
          className="btn"
          onClick={() => void run()}
          disabled={busy || confirm !== 'DELETE MY ACCOUNT'}
        >
          <Icon name="x" />
          Delete account
        </button>
      </div>
    </section>
  );
}
