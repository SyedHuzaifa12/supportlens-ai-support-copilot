import type { ReactNode } from 'react';
import { ApiError, isApiError } from '../api/client';
import type { TicketPriority, TicketStatus } from '../types/api';
import { PRIORITY, TICKET_STATUS, type BadgeSpec, type Tone } from '../lib/labels';
import { Icon, type IconName } from './Icon';

export function Badge({
  tone,
  icon,
  children,
  title,
  spin,
}: {
  tone: Tone;
  icon?: IconName;
  children: ReactNode;
  title?: string;
  spin?: boolean;
}) {
  return (
    <span className={`badge ${tone}${icon ? '' : ' plain'}`} title={title}>
      {icon && <Icon name={icon} className={spin ? 'spin' : ''} />}
      {children}
    </span>
  );
}

export function SpecBadge({ spec, title }: { spec: BadgeSpec; title?: string }) {
  return (
    <Badge tone={spec.tone} icon={spec.icon} title={title} spin={spec.icon === 'loader'}>
      {spec.label}
    </Badge>
  );
}

export function TicketStatusBadge({ status }: { status: TicketStatus }) {
  return <SpecBadge spec={TICKET_STATUS[status]} />;
}

export function PriorityBadge({ priority }: { priority: TicketPriority }) {
  const p = PRIORITY[priority];
  return (
    <span className={`prio ${p.cls}`} title={`Priority: ${p.label}`}>
      <span className="bars" aria-hidden="true">
        <i />
        <i />
        <i />
      </span>
      {p.label}
      <span className="sr-only"> priority</span>
    </span>
  );
}

export function Callout({
  tone,
  icon,
  children,
  className = '',
}: {
  tone?: 'warn' | 'bad' | 'ok' | 'info';
  icon?: IconName;
  children: ReactNode;
  className?: string;
}) {
  const ic: IconName =
    icon ?? (tone === 'warn' ? 'alert' : tone === 'bad' ? 'xCircle' : tone === 'ok' ? 'checkCircle' : 'info');
  return (
    <div className={`callout ${tone ?? ''} ${className}`.trim()}>
      <Icon name={ic} />
      <div>{children}</div>
    </div>
  );
}

export function SimulatedNotice({ compact }: { compact?: boolean }) {
  return (
    <span className={compact ? 'sim-note compact' : 'sim-note'}>
      <Icon name="shield" size="xs" />
      Simulated action — no external system is changed.
    </span>
  );
}

export function Empty({
  title,
  icon,
  children,
  center,
  action,
}: {
  title: string;
  icon?: IconName;
  children?: ReactNode;
  center?: boolean;
  action?: ReactNode;
}) {
  return (
    <div className={`empty${center ? ' center' : ''}`}>
      <div className="e-title">
        {icon && <Icon name={icon} />}
        {title}
      </div>
      {children && <div>{children}</div>}
      {action}
    </div>
  );
}

/** Error state that separates "backend unreachable" from permission/not-found/contract problems. */
export function ErrorState({
  error,
  onRetry,
  what = 'this data',
  compact,
}: {
  error: unknown;
  onRetry?: () => void;
  what?: string;
  compact?: boolean;
}) {
  const e: ApiError | null = isApiError(error) ? error : null;
  let title = `Could not load ${what}`;
  let icon: IconName = 'xCircle';
  let body: ReactNode = e?.message ?? 'Something went wrong.';
  if (e?.isUnreachable) {
    title = 'Backend unreachable';
    icon = 'plug';
    body = 'The SupportLens API did not respond. Check that the backend is running, then retry.';
  } else if (e?.status === 401) {
    title = 'Demo identity not accepted';
    icon = 'lock';
  } else if (e?.status === 403) {
    title = 'Not permitted';
    icon = 'lock';
  } else if (e?.status === 404) {
    title = 'Not found';
    icon = 'search';
    body = `${e.message} It may not exist, or it belongs to another tenant (the API does not distinguish the two).`;
  } else if (e?.kind === 'invalid_response') {
    title = 'Unexpected response from the backend';
    icon = 'alert';
  }
  return (
    <div className={`empty error-state${compact ? '' : ' center'}`} role="alert">
      <div className="e-title">
        <Icon name={icon} />
        {title}
      </div>
      <div>{body}</div>
      {e?.code && (
        <div className="caption mono">
          {e.code}
          {e.requestId ? ` · request ${e.requestId}` : ''}
        </div>
      )}
      {onRetry && !(e?.status === 404 || e?.status === 403) && (
        <button type="button" className="btn sm" onClick={onRetry}>
          <Icon name="refresh" size="sm" />
          Retry
        </button>
      )}
    </div>
  );
}

export function Skel({ w = '100%', h }: { w?: string | number; h?: number }) {
  return <div className="skel" style={{ width: w, height: h }} aria-hidden="true" />;
}

export function SkeletonBlock({ lines = 3 }: { lines?: number }) {
  const widths = ['80%', '92%', '64%', '72%', '86%'];
  return (
    <div style={{ display: 'grid', gap: 10 }} aria-busy="true" aria-label="Loading">
      {Array.from({ length: lines }, (_, i) => (
        <Skel key={i} w={widths[i % widths.length]} />
      ))}
    </div>
  );
}

export function Confidence({ value }: { value: string }) {
  const cls = value === 'HIGH' ? 'high' : value === 'MEDIUM' ? 'medium' : value === 'LOW' ? 'low' : '';
  const label = value.charAt(0) + value.slice(1).toLowerCase();
  return (
    <span
      className={`conf ${cls}`}
      title="A label assigned by the model and checked by code rules — not a calibrated probability"
    >
      <span className="pips" aria-hidden="true">
        <i />
        <i />
        <i />
      </span>
      Confidence: {label}
      <span className="caption">· model label, not calibrated</span>
    </span>
  );
}

export function KV({ rows }: { rows: [ReactNode, ReactNode][] }) {
  return (
    <dl className="kv">
      {rows.map(([k, v], i) => (
        <div key={i} style={{ display: 'contents' }}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function NotExposed({ what }: { what: string }) {
  return (
    <span className="caption not-exposed">
      <Icon name="eyeOff" size="xs" /> {what}: not exposed by the current API
    </span>
  );
}
