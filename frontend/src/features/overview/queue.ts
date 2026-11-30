import type { IconName } from '../../components/Icon';
import type { TicketRunInfo } from '../../hooks/useLatestRuns';
import { actionLabel } from '../../lib/labels';
import type { TicketSummary } from '../../types/api';

export interface QueueItem {
  ticket: TicketSummary;
  title: string;
  icon: IconName;
  tone: string;
  bg: string;
  search: string;
}

/** What needs a human, derived only from the latest run of each unresolved ticket. */
export function deriveQueue(items: TicketRunInfo[]): QueueItem[] {
  const out: QueueItem[] = [];
  for (const i of items) {
    const t = i.ticket;
    if (i.latest === null) {
      out.push({
        ticket: t,
        title: 'Not analysed yet',
        icon: 'play',
        tone: 'var(--steel)',
        bg: 'var(--steel-subtle)',
        search: '',
      });
      continue;
    }
    const d = i.detail;
    if (!i.latest || !d) continue;
    const pending = d.proposed_actions.filter((a) => a.approval_status === 'pending');
    pending.forEach((a) =>
      out.push({
        ticket: t,
        title: `Decide: ${actionLabel(a.action_type).toLowerCase()} (simulated)`,
        icon: 'zap',
        tone: 'var(--accent)',
        bg: 'var(--accent-subtle)',
        search: '',
      }),
    );
    if (pending.length) continue;
    if (d.status.startsWith('FAILED')) {
      out.push({
        ticket: t,
        title: `Latest analysis failed${d.error ? ` — ${d.error.code}` : ''}`,
        icon: 'xCircle',
        tone: 'var(--danger)',
        bg: 'var(--danger-subtle)',
        search: '',
      });
    } else if (d.diagnosis?.status === 'INSUFFICIENT_EVIDENCE') {
      out.push({
        ticket: t,
        title: 'Review the clarification request draft',
        icon: 'clarify',
        tone: 'var(--warning)',
        bg: 'var(--warning-subtle)',
        search: '',
      });
    } else if (d.status === 'COMPLETED_NEEDS_ESCALATION') {
      out.push({
        ticket: t,
        title: 'Escalation recommended — review',
        icon: 'flag',
        tone: 'var(--blue)',
        bg: 'var(--blue-subtle)',
        search: '',
      });
    } else if (d.status === 'COMPLETED_AWAITING_REVIEW') {
      out.push({
        ticket: t,
        title: 'Review diagnosis and reply draft',
        icon: 'target',
        tone: 'var(--blue)',
        bg: 'var(--blue-subtle)',
        search: '',
      });
    }
  }
  return out;
}
