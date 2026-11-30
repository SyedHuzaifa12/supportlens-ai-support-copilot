import { HUMAN_AUDIT_TYPES } from '../../lib/labels';
import type { AuditEventView } from '../../types/api';

export type Family = 'all' | 'human' | 'actions' | 'analysis';
export const FAMILIES: [Family, string][] = [
  ['all', 'All'],
  ['human', 'Human decisions'],
  ['actions', 'Actions'],
  ['analysis', 'Verification and guardrails'],
];

export function matchesFamily(e: AuditEventView, f: Family): boolean {
  if (f === 'all') return true;
  if (f === 'human') return HUMAN_AUDIT_TYPES.has(e.event_type) && e.actor_user_id != null;
  if (f === 'actions') return e.event_type.startsWith('action.');
  return e.event_type.startsWith('analysis.');
}
