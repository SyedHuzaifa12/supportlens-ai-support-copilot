import { useState } from 'react';
import { Icon } from '../../components/Icon';
import { SpecBadge } from '../../components/ui';
import { fmtTime, plural } from '../../lib/format';
import { connectorBadge } from '../../lib/labels';
import type { TicketDetail } from '../../types/api';

/** Customer request + account context, exactly as returned by GET /api/v1/tickets/{id}. */
export function TicketCard({ ticket }: { ticket: TicketDetail }) {
  const [showEvents, setShowEvents] = useState(false);
  const c = ticket.customer;
  const ticketConnector = ticket.connectors.find((x) => x.integration_key === ticket.integration_key);
  return (
    <div className="pane tk">
      <div className="tk-msg">
        <p className="tk-quote">“{ticket.message}”</p>
        <div className="caption tk-from">
          {c.name} · opened {fmtTime(ticket.created_at)} UTC
        </div>
      </div>
      <dl className="kv tk-facts">
        <dt>Account</dt>
        <dd>
          {c.name} <span className="caption mono">{c.external_ref}</span>
          <div className="caption">
            {c.plan} plan · account {c.status}
            {c.product_version ? ` · product v${c.product_version}` : ''}
          </div>
        </dd>
        <dt>Integration</dt>
        <dd>
          {ticket.integration_key ? (
            <span className="mono">{ticket.integration_key}</span>
          ) : (
            <>
              <span style={{ color: 'var(--warning)' }}>Not specified in the ticket</span>
              <div className="caption">{plural(ticket.connectors.length, 'connector')} on this account</div>
            </>
          )}
        </dd>
        {ticket.connectors.length > 0 && (
          <>
            <dt>Connectors</dt>
            <dd style={{ display: 'grid', gap: 6 }}>
              {ticket.connectors.map((k) => (
                <span key={k.integration_key} className="row wrap" style={{ gap: 6 }}>
                  {k.display_name}
                  <SpecBadge spec={connectorBadge(k.status)} />
                  <span className="caption">
                    last success {k.last_success_at ? `${fmtTime(k.last_success_at)} UTC` : 'never recorded'}
                  </span>
                </span>
              ))}
            </dd>
          </>
        )}
        {ticketConnector?.last_attempt_at && (
          <>
            <dt>Last attempt</dt>
            <dd className="num">{fmtTime(ticketConnector.last_attempt_at)} UTC</dd>
          </>
        )}
        <dt>Sync events</dt>
        <dd>
          {ticket.recent_sync_events.length === 0 ? (
            <span className="caption">
              None returned{ticket.integration_key ? '' : ' (no integration on the ticket)'}
            </span>
          ) : (
            <>
              <button
                type="button"
                className="disclosure-btn"
                aria-expanded={showEvents}
                onClick={() => setShowEvents((s) => !s)}
              >
                <Icon name="chevR" size="sm" className="chev" />
                {plural(ticket.recent_sync_events.length, 'recent event')}
              </button>
              {showEvents && (
                <ul className="sync-events">
                  {ticket.recent_sync_events.map((e) => (
                    <li key={e.id}>
                      <span className={`dot ${e.outcome}`} aria-hidden="true" />
                      <span className="num caption">{fmtTime(e.occurred_at)}</span>
                      <span className="mono">{e.event_type}</span>
                      <span className={e.outcome === 'failure' ? 'bad-text' : 'muted'}>{e.outcome}</span>
                      {e.error_code && <span className="mono caption">{e.error_code}</span>}
                    </li>
                  ))}
                </ul>
              )}
            </>
          )}
        </dd>
      </dl>
    </div>
  );
}
