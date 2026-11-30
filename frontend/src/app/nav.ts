import type { IconName } from '../components/Icon';

export interface NavDef {
  to: string;
  label: string;
  icon: IconName;
}
export const PRIMARY_NAV: NavDef[] = [
  { to: '/overview', label: 'Overview', icon: 'command' },
  { to: '/tickets', label: 'Tickets', icon: 'inbox' },
  { to: '/knowledge', label: 'Knowledge', icon: 'book' },
  { to: '/audit', label: 'Audit', icon: 'shieldCheck' },
];
export const REVIEWER_NAV: NavDef[] = [
  { to: '/architecture', label: 'Architecture', icon: 'network' },
  { to: '/evaluation', label: 'Evaluation', icon: 'gauge' },
];

/** Shown to signed-in permanent accounts (Workspaces) and inside a selected workspace (the rest). */
export const ACCOUNT_NAV: NavDef[] = [{ to: '/workspaces', label: 'Workspaces', icon: 'building' }];
export const WORKSPACE_NAV: NavDef[] = [
  { to: '/integrations', label: 'Integrations', icon: 'plug' },
  { to: '/usage', label: 'Usage', icon: 'gauge' },
  { to: '/settings', label: 'Settings', icon: 'cog' },
];
