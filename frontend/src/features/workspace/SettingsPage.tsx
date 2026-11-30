import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { describeError } from '../../api/client';
import {
  createInvitation,
  deleteOrganization,
  exportOrganization,
  getOrganization,
  listInvitations,
  listMembers,
  removeMember,
  revokeInvitation,
  updateMember,
  updateOrganization,
} from '../../api/saas';
import { Icon } from '../../components/Icon';
import { Badge, Callout, Empty, ErrorState, KV, SkeletonBlock } from '../../components/ui';
import { useToast } from '../../components/toastContext';
import { queryCache } from '../../hooks/queryCache';
import { qk, useApiQuery } from '../../hooks/useApiQuery';
import { useIdentity } from '../../hooks/useIdentity';
import { fmtTime } from '../../lib/format';
import type { InvitationCreated, OrgRole } from '../../types/saas';
import { setWorkspace, useWorkspaceId } from '../../workspace/workspace';

const ROLES: OrgRole[] = ['viewer', 'agent', 'admin', 'owner'];

/** Workspace settings: profile, members, invitations, export and deletion — each section shown only to the
 * roles the server would allow (the server enforces it regardless). */
export default function SettingsPage() {
  const workspace = useWorkspaceId();
  const me = useIdentity();
  const perms = new Set(me.identity?.permissions ?? []);
  const org = useApiQuery(workspace ? qk.organization : null, (s) => getOrganization(s));
  if (!workspace)
    return (
      <div className="page scroll">
        <Empty center title="No workspace selected" icon="building">
          Settings belong to a workspace. Choose one on the Workspaces page.
        </Empty>
      </div>
    );
  return (
    <div className="page scroll view-enter">
      <div className="page-head">
        <div>
          <h1 className="page-title">Workspace settings</h1>
          <p className="page-sub">
            {org.data ? (
              <>
                {org.data.name} · your role <b>{org.data.role}</b>
              </>
            ) : (
              'Loading…'
            )}
          </p>
        </div>
      </div>
      <div className="saas-stack">
        {org.status === 'error' && (
          <ErrorState error={org.error} onRetry={org.refetch} what="the workspace" />
        )}
        {org.data && <Profile canEdit={perms.has('organization.settings')} />}
        {perms.has('members.manage') ? (
          <Members />
        ) : (
          <Callout tone="info">Only admins and owners can see and manage members.</Callout>
        )}
        {perms.has('organization.export') && <ExportData />}
        {perms.has('organization.delete') && org.data && <DangerZone name={org.data.name} />}
      </div>
    </div>
  );
}

function Profile({ canEdit }: { canEdit: boolean }) {
  const org = useApiQuery(qk.organization, (s) => getOrganization(s));
  const toast = useToast();
  const [name, setName] = useState('');
  const [retention, setRetention] = useState('');
  if (!org.data) return <SkeletonBlock lines={2} />;
  const save = async (e: FormEvent) => {
    e.preventDefault();
    try {
      await updateOrganization({
        ...(name.trim() ? { name: name.trim() } : {}),
        ...(retention ? { data_retention_days: Number(retention) } : {}),
      });
      queryCache.invalidate(qk.organization);
      queryCache.invalidate(qk.organizations);
      toast('Saved', 'Workspace settings updated.', 'ok');
      setName('');
      setRetention('');
    } catch (err) {
      toast('Could not save', describeError(err), 'bad');
    }
  };
  return (
    <section className="pane">
      <div className="pane-head">
        <span className="pane-title">Profile</span>
      </div>
      <div className="pane-body saas-stack">
        <KV
          rows={[
            ['Name', org.data.name],
            ['Slug', <span className="mono">{org.data.slug}</span>],
            ['Plan', org.data.plan],
            ['Active members', String(org.data.active_members)],
            [
              'Declared retention',
              org.data.data_retention_days ? `${org.data.data_retention_days} days` : 'Until deleted',
            ],
            ['Created', fmtTime(org.data.created_at)],
          ]}
        />
        {canEdit && (
          <form className="form-grid" onSubmit={(e) => void save(e)}>
            <div className="field">
              <label htmlFor="org-name">New name</label>
              <input
                id="org-name"
                className="text-input"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="org-ret">Retention (days, 30–3650)</label>
              <input
                id="org-ret"
                type="number"
                min={30}
                max={3650}
                className="text-input"
                value={retention}
                onChange={(e) => setRetention(e.target.value)}
              />
            </div>
            <button type="submit" className="btn" disabled={!name.trim() && !retention}>
              Save
            </button>
          </form>
        )}
      </div>
    </section>
  );
}

function Members() {
  const me = useIdentity();
  const toast = useToast();
  const members = useApiQuery(qk.members, (s) => listMembers(s));
  const invitations = useApiQuery(qk.invitations, (s) => listInvitations(s));
  const [email, setEmail] = useState('');
  const [role, setRole] = useState<OrgRole>('agent');
  const [created, setCreated] = useState<InvitationCreated | null>(null);
  const isOwner = me.identity?.org_role === 'owner';
  const assignable = ROLES.filter((r) => isOwner || r !== 'owner');

  const act = async (fn: () => Promise<unknown>, done: string) => {
    try {
      await fn();
      queryCache.invalidate(qk.members);
      queryCache.invalidate(qk.invitations);
      toast(done, undefined, 'ok');
    } catch (err) {
      toast('Not changed', describeError(err), 'bad');
    }
  };
  const invite = async (e: FormEvent) => {
    e.preventDefault();
    try {
      setCreated(await createInvitation(email.trim(), role));
      setEmail('');
      queryCache.invalidate(qk.invitations);
    } catch (err) {
      toast('Invitation not created', describeError(err), 'bad');
    }
  };
  const link = created ? (created.accept_url ?? `${window.location.origin}${created.accept_path}`) : '';

  return (
    <section className="pane">
      <div className="pane-head">
        <span className="pane-title">Members</span>
      </div>
      <div className="pane-body saas-stack">
        {members.status === 'error' && (
          <ErrorState error={members.error} onRetry={members.refetch} what="members" />
        )}
        {members.data && (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Member</th>
                  <th>Role</th>
                  <th>Status</th>
                  <th>Joined</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {members.data.members.map((m) => {
                  const locked = m.role === 'owner' && !isOwner;
                  return (
                    <tr key={m.membership_id}>
                      <td>
                        {m.email ?? 'Deleted user'} {m.is_you && <Badge tone="b-info">you</Badge>}
                      </td>
                      <td>
                        <select
                          className="select"
                          aria-label={`Role of ${m.email ?? 'member'}`}
                          value={m.role}
                          disabled={locked || m.is_you}
                          onChange={(e) =>
                            void act(
                              () => updateMember(m.membership_id, { role: e.target.value as OrgRole }),
                              'Role changed',
                            )
                          }
                        >
                          {(locked ? ROLES : assignable).map((r) => (
                            <option key={r} value={r}>
                              {r}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td>
                        <Badge tone={m.status === 'active' ? 'b-ok' : 'b-warn'}>{m.status}</Badge>
                      </td>
                      <td>{fmtTime(m.joined_at)}</td>
                      <td>
                        <div className="row">
                          {!m.is_you && !locked && (
                            <button
                              type="button"
                              className="btn sm"
                              onClick={() =>
                                void act(
                                  () =>
                                    updateMember(m.membership_id, {
                                      status: m.status === 'active' ? 'disabled' : 'active',
                                    }),
                                  m.status === 'active' ? 'Member disabled' : 'Member re-enabled',
                                )
                              }
                            >
                              {m.status === 'active' ? 'Disable' : 'Enable'}
                            </button>
                          )}
                          {!locked && (
                            <button
                              type="button"
                              className="btn sm ghost"
                              onClick={() =>
                                void act(
                                  () => removeMember(m.membership_id),
                                  m.is_you ? 'You left' : 'Member removed',
                                )
                              }
                            >
                              {m.is_you ? 'Leave' : 'Remove'}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        <form className="form-grid" onSubmit={(e) => void invite(e)}>
          <div className="field">
            <label htmlFor="inv-email">Invite by email</label>
            <input
              id="inv-email"
              type="email"
              required
              className="text-input"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="inv-role">Role</label>
            <select
              id="inv-role"
              className="select"
              value={role}
              onChange={(e) => setRole(e.target.value as OrgRole)}
            >
              {assignable.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </div>
          <button type="submit" className="btn primary">
            <Icon name="send" />
            Create invitation
          </button>
        </form>
        {created && (
          <Callout tone="ok">
            Share this one-time link with <b>{created.invitation.email}</b> (it is shown only now and expires
            on {fmtTime(created.invitation.expires_at)}). Only that email address can accept it.
            <div className="code-box secret-once mono">{link}</div>
          </Callout>
        )}
        {invitations.data && invitations.data.invitations.length > 0 && (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Pending invitation</th>
                  <th>Role</th>
                  <th>Expires</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {invitations.data.invitations.map((i) => (
                  <tr key={i.invitation_id}>
                    <td>{i.email}</td>
                    <td>{i.role}</td>
                    <td>{fmtTime(i.expires_at)}</td>
                    <td>
                      <button
                        type="button"
                        className="btn sm ghost"
                        onClick={() =>
                          void act(() => revokeInvitation(i.invitation_id), 'Invitation revoked')
                        }
                      >
                        Revoke
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}

function ExportData() {
  const toast = useToast();
  const [busy, setBusy] = useState(false);
  const run = async () => {
    setBusy(true);
    try {
      const data = await exportOrganization();
      const url = URL.createObjectURL(
        new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }),
      );
      const a = document.createElement('a');
      a.href = url;
      a.download = 'supportlens-workspace-export.json';
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      toast('Export failed', describeError(err), 'bad');
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="pane">
      <div className="pane-head">
        <span className="pane-title">Export</span>
      </div>
      <div className="pane-body form-grid">
        <p className="caption">
          Downloads every record this workspace owns as JSON (tickets, customers, documents with their text,
          runs, approvals, audit and usage). Credentials and embedding vectors are never included.
        </p>
        <button type="button" className="btn" onClick={() => void run()} disabled={busy}>
          <Icon name={busy ? 'loader' : 'arrowD'} className={busy ? 'spin' : ''} />
          Export workspace data
        </button>
      </div>
    </section>
  );
}

function DangerZone({ name }: { name: string }) {
  const toast = useToast();
  const navigate = useNavigate();
  const [confirm, setConfirm] = useState('');
  const [busy, setBusy] = useState(false);
  const run = async () => {
    setBusy(true);
    try {
      const report = await deleteOrganization(confirm);
      const rows = Object.values(report.row_counts).reduce((a, b) => a + b, 0);
      toast('Workspace deleted', `${rows} records were erased.`, 'ok');
      setWorkspace(null);
      navigate('/workspaces');
    } catch (err) {
      toast('Not deleted', describeError(err), 'bad');
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="pane">
      <div className="pane-head">
        <span className="pane-title">Delete workspace</span>
      </div>
      <div className="pane-body form-grid">
        <Callout tone="bad">
          Permanently erases every ticket, document, run, approval, audit event and usage record of this
          workspace and disconnects its integrations. This cannot be undone — export first if you need a copy.
        </Callout>
        <div className="field">
          <label htmlFor="del-org">Type the workspace name ({name})</label>
          <input
            id="del-org"
            className="text-input"
            value={confirm}
            onChange={(e) => setConfirm(e.target.value)}
          />
        </div>
        <button type="button" className="btn" disabled={busy || confirm !== name} onClick={() => void run()}>
          <Icon name="x" />
          Delete workspace
        </button>
      </div>
    </section>
  );
}
