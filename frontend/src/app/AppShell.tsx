import { useEffect, useRef, useState, type ReactNode } from 'react';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { apiConfig } from '../api/client';
import { useAuth } from '../auth/authContext';
import { useIdentity } from '../hooks/useIdentity';
import { BrandMark } from '../components/brand';
import { CommandPalette } from '../components/CommandPalette';
import { Icon } from '../components/Icon';
import { ACCOUNT_NAV, PRIMARY_NAV, REVIEWER_NAV, WORKSPACE_NAV, type NavDef } from './nav';
import { Drawer } from '../components/overlays';
import { useAnalyses } from '../hooks/analysisStore';
import { useConnection, type ConnectionState } from '../hooks/useConnection';
import { usePreferences } from '../hooks/preferencesContext';
import { useWorkspaceTickets } from '../hooks/useTickets';

function NavItems({ onNavigate }: { onNavigate?: () => void }) {
  const tickets = useWorkspaceTickets();
  const me = useIdentity();
  const auth = useAuth();
  const permanent =
    me.identity?.permanent_account === true || (auth.status === 'signed_in' && !auth.isAnonymous);
  const inWorkspace = me.identity?.organization_kind === 'customer';
  const analyses = useAnalyses();
  const location = useLocation();
  const openCount = tickets.items.filter((t) => t.status !== 'resolved').length;
  const counts: Record<string, ReactNode> = {
    '/overview':
      analyses.pending.size > 0 ? (
        <span className="count attn" title="An analysis is running">
          ●
        </span>
      ) : null,
    '/tickets':
      tickets.data && openCount > 0 ? (
        <span
          className="count"
          title={`${openCount} unresolved ticket${openCount === 1 ? '' : 's'}${tickets.complete ? '' : ' in the first 200'}`}
        >
          {openCount}
          {tickets.complete ? '' : '+'}
        </span>
      ) : null,
  };
  const item = (n: NavDef) => {
    // Tickets stays highlighted inside an investigation (/tickets/:id).
    const active =
      location.pathname === n.to || (n.to === '/tickets' && location.pathname.startsWith('/tickets/'));
    return (
      <NavLink
        key={n.to}
        to={n.to}
        className="nav-item"
        aria-current={active ? 'page' : undefined}
        title={n.label}
        onClick={onNavigate}
      >
        <Icon name={n.icon} />
        <span className="lbl">{n.label}</span>
        {counts[n.to]}
      </NavLink>
    );
  };
  return (
    <div className="nav-list scroll">
      {PRIMARY_NAV.map(item)}
      {(permanent || inWorkspace || auth.isAnonymous) && <hr className="nav-div" />}
      {(permanent || auth.isAnonymous) && ACCOUNT_NAV.map(item)}
      {inWorkspace && WORKSPACE_NAV.map(item)}
      <hr className="nav-div" />
      {REVIEWER_NAV.map(item)}
    </div>
  );
}

const CONN: Record<ConnectionState, { label: string; cls: string; title: string }> = {
  checking: { label: 'Checking API…', cls: 'checking', title: 'Probing /health and /ready' },
  ready: {
    label: 'API ready',
    cls: 'ok',
    title: 'GET /health ok · GET /ready: database, pgvector and migrations ok',
  },
  not_ready: { label: 'API not ready', cls: 'warn', title: 'GET /ready reports a failed dependency' },
  unreachable: { label: 'API unreachable', cls: 'bad', title: 'GET /health did not answer' },
};

function ConnectionPill() {
  const { state, readiness, recheck } = useConnection();
  const c = CONN[state];
  const failed = readiness?.checks.filter((x) => x.status !== 'ok').map((x) => x.name) ?? [];
  return (
    <button
      type="button"
      className={`conn-pill ${c.cls}`}
      onClick={recheck}
      title={`${c.title}${failed.length ? ` (failed: ${failed.join(', ')})` : ''}. Click to re-check.`}
      aria-label={`${c.label}. Re-check connection`}
    >
      <i aria-hidden="true" />
      <span className="lbl">{c.label}</span>
    </button>
  );
}

function PrefsMenu() {
  const [open, setOpen] = useState(false);
  const auth = useAuth();
  const me = useIdentity();
  const inWorkspace = me.identity?.organization_kind === 'customer';
  const chipTitle = inWorkspace ? 'Your workspace' : 'Demo workspace';
  const whoSubtitle =
    auth.status === 'signed_in'
      ? inWorkspace
        ? `Role: ${me.identity?.org_role ?? '…'}`
        : me.readOnly
          ? 'Demo · read-only'
          : 'Signed-in session'
      : 'Server-resolved identity';
  const whoDetail =
    auth.status === 'signed_in'
      ? auth.isAnonymous
        ? 'Anonymous demo session (Supabase)'
        : `Signed in as ${auth.email ?? 'a permanent account'}`
      : apiConfig.demoUser
        ? `Demo user selector: ${apiConfig.demoUser}`
        : me.identity?.email
          ? `Backend's default demo user (${me.identity.email})`
          : "Backend's default demo user";
  const { theme, setTheme, motion, setMotion } = usePreferences();
  const ref = useRef<HTMLDivElement>(null);
  const btn = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node) && !btn.current?.contains(e.target as Node))
        setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false);
        btn.current?.focus();
      }
    };
    document.addEventListener('mousedown', onDoc);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDoc);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);
  return (
    <div className="prefs-wrap">
      <button
        ref={btn}
        type="button"
        className="user-chip"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        aria-label={`${chipTitle} — identity and display preferences`}
      >
        <span className="avatar" aria-hidden="true">
          <Icon name="user" size="sm" />
        </span>
        <span className="who">
          {chipTitle}
          <small>{whoSubtitle}</small>
        </span>
        <Icon name="chevD" size="sm" />
      </button>
      {open && (
        <div ref={ref} className="pmenu open prefs-menu" role="dialog" aria-label="Identity and preferences">
          <div className="pm-head">
            <span className="avatar" aria-hidden="true">
              <Icon name="user" size="sm" />
            </span>
            <div>
              <b>{chipTitle}</b>
              <span className="caption">{whoDetail}</span>
            </div>
          </div>
          <div className="pm-sec">
            <div className="pm-label">Identity</div>
            <p className="caption" style={{ color: 'var(--text-2)' }}>
              {auth.status === 'disabled'
                ? 'Local development identity (X-Demo-User selector), not authentication. The backend resolves the tenant and role on every request; this app never sends them and has no role switcher.'
                : 'Signed in with a verified Supabase session. The backend checks the token on every request and decides the workspace and permissions itself; this app never sends them.'}
            </p>
            {me.identity && (
              <p className="caption" style={{ color: 'var(--text-2)' }}>
                Workspace <span className="mono">{me.identity.tenant_slug}</span> ·{' '}
                {me.readOnly ? 'read-only' : `role ${me.identity.role}`}
                {me.notice ? ` — ${me.notice}` : ''}
              </p>
            )}
            {auth.status === 'signed_in' && (
              <button
                type="button"
                className="btn sm"
                onClick={() => void auth.signOut()}
                disabled={auth.busy}
              >
                <Icon name="x" size="sm" />
                {auth.isAnonymous ? 'End demo session' : 'Sign out'}
              </button>
            )}
          </div>
          <div className="pm-sec">
            <div className="pm-row">
              <span>Theme</span>
              <div className="seg" role="group" aria-label="Theme">
                {(['dark', 'light'] as const).map((t) => (
                  <button key={t} type="button" aria-pressed={theme === t} onClick={() => setTheme(t)}>
                    <Icon name={t === 'dark' ? 'moon' : 'sun'} size="sm" />
                    {t === 'dark' ? 'Dark' : 'Light'}
                  </button>
                ))}
              </div>
            </div>
            <div className="pm-row">
              <span>Motion</span>
              <div className="seg" role="group" aria-label="Motion">
                {(['system', 'reduce'] as const).map((m) => (
                  <button key={m} type="button" aria-pressed={motion === m} onClick={() => setMotion(m)}>
                    {m === 'system' ? 'System' : 'Reduced'}
                  </button>
                ))}
              </div>
            </div>
          </div>
          <div className="pm-foot">
            {inWorkspace
              ? 'Your workspace data · approvals are audited · nothing is sent to customers automatically.'
              : 'Synthetic data · simulated actions.'}
          </div>
        </div>
      )}
    </div>
  );
}

/** Honest label for what the user is looking at: the synthetic demo, or their own workspace's data. */
function WorkspacePill() {
  const me = useIdentity();
  const navigate = useNavigate();
  if (me.identity?.organization_kind === 'customer')
    return (
      <button
        type="button"
        className="demo-pill"
        title="Your organization's own data. Switch workspace."
        onClick={() => navigate('/workspaces')}
      >
        <i />
        <span>
          Workspace<span className="lbl-long"> · your data</span>
        </span>
      </button>
    );
  return (
    <span className="demo-pill" title="Synthetic tenants and data; demo identity; actions are simulated.">
      <i />
      <span>
        Demo<span className="lbl-mid"> workspace</span>
        <span className="lbl-long"> · synthetic data</span>
      </span>
    </span>
  );
}

function Crumbs() {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const all = [...PRIMARY_NAV, ...REVIEWER_NAV, ...ACCOUNT_NAV, ...WORKSPACE_NAV];
  const inv = pathname.match(/^\/tickets\/([^/]+)/);
  if (inv) {
    return (
      <nav className="crumbs" aria-label="Breadcrumb">
        <button type="button" className="crumb-link hide-sm" onClick={() => navigate('/tickets')}>
          Tickets
        </button>
        <span className="sep hide-sm">/</span>
        <b>Investigation</b>
      </nav>
    );
  }
  const page = all.find((n) => pathname.startsWith(n.to));
  return (
    <nav className="crumbs" aria-label="Breadcrumb">
      <b>{page?.label ?? 'SupportLens'}</b>
    </nav>
  );
}

export function AppShell() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const location = useLocation();
  const mainRef = useRef<HTMLElement>(null);
  const isMac = typeof navigator !== 'undefined' && /Mac/i.test(navigator.platform || '');

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen(true);
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, []);

  // Move focus to the main region on navigation (screen-reader and keyboard users land on new content).
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    mainRef.current?.focus({ preventScroll: true });
    setMenuOpen(false);
  }, [location.pathname]);

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <div className="app">
        <nav className="nav" aria-label="Primary">
          <div className="brand">
            <BrandMark />
            <span className="brand-name">SupportLens</span>
          </div>
          <NavItems />
        </nav>
        <div className="main">
          <header className="topbar">
            <button
              type="button"
              className="icon-btn menu-btn"
              onClick={() => setMenuOpen(true)}
              aria-label="Open navigation"
              aria-expanded={menuOpen}
            >
              <Icon name="menu" />
            </button>
            <Crumbs />
            <button
              type="button"
              className="search-trigger"
              onClick={() => setPaletteOpen(true)}
              aria-label={`Search or jump to (${isMac ? 'Command' : 'Ctrl'} K)`}
            >
              <Icon name="search" size="sm" />
              <span className="lbl">Search tickets or jump to…</span>
              <span className="kbd">{isMac ? '⌘' : 'Ctrl'} K</span>
            </button>
            <ConnectionPill />
            <WorkspacePill />
            <PrefsMenu />
          </header>
          <main id="main" tabIndex={-1} ref={mainRef}>
            <Outlet />
          </main>
        </div>
      </div>
      <Drawer open={menuOpen} side="left" label="Navigation" onClose={() => setMenuOpen(false)}>
        <div className="brand" style={{ borderBottom: 0, padding: 0, marginBottom: 8 }}>
          <BrandMark />
          <span className="brand-name">SupportLens</span>
        </div>
        <div className="mobile-nav">
          <NavItems onNavigate={() => setMenuOpen(false)} />
        </div>
      </Drawer>
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
    </>
  );
}
