import { useEffect, useRef, useState, type FormEvent } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { describeError } from '../../api/client';
import {
  completeZendesk,
  disconnectConnection,
  listIntegrations,
  setWebhookSecret,
  startZendesk,
  syncConnection,
  testConnection,
} from '../../api/saas';
import { apiConfig } from '../../api/client';
import { Icon } from '../../components/Icon';
import { Badge, Callout, Empty, ErrorState, KV, SkeletonBlock } from '../../components/ui';
import { useToast } from '../../components/toastContext';
import { queryCache } from '../../hooks/queryCache';
import { qk, useApiQuery } from '../../hooks/useApiQuery';
import { useIdentity } from '../../hooks/useIdentity';
import { fmtTime } from '../../lib/format';
import type { ConnectionView } from '../../types/saas';
import { useWorkspaceId } from '../../workspace/workspace';

const STATUS_TONE = { connected: 'b-ok', pending: 'b-run', error: 'b-bad', disconnected: 'b-steel' } as const;

/** Zendesk connection for the selected workspace. Status comes only from the server: a connection is shown as
 * "synced" only after a real sync job finished against the customer's own Zendesk. */
export default function IntegrationsPage() {
  const workspace = useWorkspaceId();
  const me = useIdentity();
  const canManage = me.identity?.capabilities.manage_integrations === true;
  const data = useApiQuery(workspace ? qk.integrations : null, (s) => listIntegrations(s));
  const toast = useToast();
  const [subdomain, setSubdomain] = useState('');
  if (!workspace)
    return (
      <div className="page scroll">
        <Empty center title="No workspace selected" icon="plug">
          Integrations belong to a workspace. The public demo never connects to a real helpdesk.
        </Empty>
      </div>
    );
  const live = data.data?.connections.find((c) => c.status !== 'disconnected') ?? null;

  const connect = async (e: FormEvent) => {
    e.preventDefault();
    try {
      const { authorize_url } = await startZendesk(subdomain.trim().toLowerCase());
      window.location.assign(authorize_url);
    } catch (err) {
      toast('Could not start the connection', describeError(err), 'bad');
    }
  };

  return (
    <div className="page scroll view-enter">
      <div className="page-head">
        <div>
          <h1 className="page-title">Integrations</h1>
          <p className="page-sub">
            Zendesk: read-only incremental ticket sync, plus (when enabled by the operator) posting a reviewed
            draft as an internal note. Nothing is ever sent to your customers automatically.
          </p>
        </div>
      </div>
      <div className="saas-stack">
        {data.status === 'loading' && <SkeletonBlock lines={3} />}
        {data.status === 'error' && (
          <ErrorState error={data.error} onRetry={data.refetch} what="integrations" />
        )}
        {data.data && !data.data.zendesk_configured && (
          <Callout tone="warn">
            Zendesk is not configured on this server yet (OAuth client and encryption key). Ask the operator
            to complete the setup in docs/22.
          </Callout>
        )}
        {data.data && !live && canManage && data.data.zendesk_configured && (
          <section className="pane">
            <div className="pane-head">
              <span className="pane-title">Connect Zendesk</span>
            </div>
            <form className="pane-body form-grid" onSubmit={(e) => void connect(e)}>
              <div className="field">
                <label htmlFor="zd-sub">Zendesk subdomain</label>
                <input
                  id="zd-sub"
                  className="text-input mono"
                  pattern="[a-z0-9][a-z0-9-]{0,62}"
                  required
                  value={subdomain}
                  onChange={(e) => setSubdomain(e.target.value)}
                  placeholder="yourcompany"
                />
                <span className="caption">https://{subdomain || 'yourcompany'}.zendesk.com</span>
              </div>
              <button type="submit" className="btn primary">
                <Icon name="link" />
                Continue to Zendesk
              </button>
            </form>
          </section>
        )}
        {data.data && !live && !canManage && <Empty title="No integration connected" icon="plug" />}
        {live && <Connection conn={live} canManage={canManage} />}
      </div>
    </div>
  );
}

function Connection({ conn, canManage }: { conn: ConnectionView; canManage: boolean }) {
  const toast = useToast();
  const [secret, setSecret] = useState('');
  const run = async (fn: () => Promise<unknown>, done: string) => {
    try {
      await fn();
      queryCache.invalidate(qk.integrations);
      toast(done, undefined, 'ok');
    } catch (err) {
      toast('Action failed', describeError(err), 'bad');
    }
  };
  const webhookUrl = `${apiConfig.baseUrl || window.location.origin}${conn.webhook_path}`;
  return (
    <section className="pane">
      <div className="pane-head">
        <span className="pane-title">Zendesk · {conn.subdomain}</span>
        <Badge tone={STATUS_TONE[conn.status]}>{conn.status}</Badge>
      </div>
      <div className="pane-body saas-stack">
        {conn.status === 'error' && (
          <Callout tone="bad">
            {conn.last_error_message ?? 'The connection needs attention.'} ({conn.last_error_code}) —
            reconnect to continue syncing.
          </Callout>
        )}
        <KV
          rows={[
            ['Scopes', <span className="mono">{conn.scopes.join(' ') || '—'}</span>],
            ['Connected', conn.connected_at ? fmtTime(conn.connected_at) : 'Not yet'],
            [
              'Last sync',
              conn.last_sync_at ? `${fmtTime(conn.last_sync_at)} (${conn.last_sync_status})` : 'Never synced',
            ],
            ['Tickets synced', String(conn.tickets_synced)],
            ['Webhook', conn.webhook_configured ? 'Signing secret stored' : 'Not configured'],
            ['Internal-note write', conn.note_write_enabled ? 'Enabled by the operator' : 'Disabled'],
          ]}
        />
        {canManage && (
          <div className="row" style={{ flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn"
              onClick={() => void run(() => testConnection(conn.connection_id), 'Connection tested')}
            >
              <Icon name="check" />
              Test
            </button>
            <button
              type="button"
              className="btn"
              disabled={conn.status !== 'connected'}
              onClick={() => void run(() => syncConnection(conn.connection_id), 'Sync queued')}
            >
              <Icon name="refresh" />
              Sync now
            </button>
            <button
              type="button"
              className="btn ghost"
              onClick={() =>
                void run(() => disconnectConnection(conn.connection_id), 'Disconnected and revoked')
              }
            >
              <Icon name="x" />
              Disconnect
            </button>
          </div>
        )}
        {canManage && conn.status !== 'pending' && (
          <form
            className="form-grid"
            onSubmit={(e) => {
              e.preventDefault();
              void run(() => setWebhookSecret(conn.connection_id, secret), 'Webhook secret stored').then(() =>
                setSecret(''),
              );
            }}
          >
            <div className="field">
              <label htmlFor="wh-secret">Webhook signing secret (from Zendesk → Webhooks)</label>
              <input
                id="wh-secret"
                type="password"
                autoComplete="off"
                className="text-input"
                minLength={16}
                value={secret}
                onChange={(e) => setSecret(e.target.value)}
              />
              <span className="caption">
                Endpoint URL: <span className="mono">{webhookUrl}</span>
              </span>
            </div>
            <button type="submit" className="btn" disabled={secret.length < 16}>
              Save secret
            </button>
          </form>
        )}
      </div>
    </section>
  );
}

/** Zendesk redirects here with ?code=&state=; the backend checks the state is ours, unused and unexpired. */
export function ZendeskCallbackPage() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const toast = useToast();
  const [error, setError] = useState<string | null>(null);
  const once = useRef(false);
  useEffect(() => {
    if (once.current) return;
    once.current = true;
    const code = params.get('code');
    const state = params.get('state');
    if (!code || !state) {
      setError(params.get('error_description') ?? 'Zendesk did not return an authorization code.');
      return;
    }
    completeZendesk(code, state).then(
      () => {
        toast('Zendesk connected', 'Run a sync to import tickets.', 'ok');
        queryCache.invalidate(qk.integrations);
        navigate('/integrations', { replace: true });
      },
      (err: unknown) => setError(describeError(err)),
    );
  }, [params, navigate, toast]);
  return (
    <div className="page scroll">
      {error ? (
        <Empty center title="Connection not completed" icon="xCircle">
          {error}
        </Empty>
      ) : (
        <Empty center title="Completing the Zendesk connection…" icon="loader" />
      )}
    </div>
  );
}
