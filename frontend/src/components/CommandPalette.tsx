import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useNavigate } from 'react-router-dom';
import { useWorkspaceTickets } from '../hooks/useTickets';
import { usePreferences } from '../hooks/preferencesContext';
import { TICKET_STATUS } from '../lib/labels';
import { Icon, type IconName } from './Icon';

interface Command {
  group: string;
  label: string;
  hint?: string;
  icon: IconName;
  run: () => void;
}

const PAGES: [string, string, IconName][] = [
  ['/overview', 'Overview', 'command'],
  ['/tickets', 'Tickets', 'inbox'],
  ['/knowledge', 'Knowledge', 'book'],
  ['/audit', 'Audit', 'shieldCheck'],
  ['/architecture', 'Architecture', 'network'],
  ['/evaluation', 'Evaluation', 'gauge'],
];

/** Jump-to palette: pages and the tickets already loaded from the API (no invented entries). */
export function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const navigate = useNavigate();
  const tickets = useWorkspaceTickets();
  const { theme, setTheme } = usePreferences();
  const [q, setQ] = useState('');
  const [idx, setIdx] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const restore = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    restore.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setQ('');
    setIdx(0);
    const t = window.setTimeout(() => input.current?.focus(), 20);
    return () => {
      window.clearTimeout(t);
      restore.current?.focus({ preventScroll: true });
    };
  }, [open]);

  const commands = useMemo<Command[]>(() => {
    const cmds: Command[] = PAGES.map(([to, label, icon]) => ({
      group: 'Go to',
      label,
      icon,
      run: () => navigate(to),
    }));
    tickets.items.forEach((t) =>
      cmds.push({
        group: 'Tickets',
        label: `${t.ticket_ref} · ${t.subject}`,
        hint: `${t.customer_name} · ${TICKET_STATUS[t.status].label}`,
        icon: t.status === 'resolved' ? 'history' : 'scan',
        run: () => navigate(`/tickets/${t.id}`),
      }),
    );
    cmds.push({
      group: 'Preferences',
      label: `Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`,
      icon: theme === 'dark' ? 'sun' : 'moon',
      run: () => setTheme(theme === 'dark' ? 'light' : 'dark'),
    });
    return cmds;
  }, [tickets.items, navigate, theme, setTheme]);

  const list = useMemo(() => {
    const toks = q.toLowerCase().split(/\s+/).filter(Boolean);
    return commands
      .filter((c) => toks.every((t) => `${c.group} ${c.label} ${c.hint ?? ''}`.toLowerCase().includes(t)))
      .slice(0, 40);
  }, [commands, q]);

  if (!open) return null;
  const runAt = (i: number) => {
    const c = list[i];
    if (!c) return;
    restore.current = null;
    onClose();
    c.run();
  };
  let group = '';
  return createPortal(
    <div className="modal-wrap" data-overlay style={{ zIndex: 'var(--z-palette)' as unknown as number }}>
      <div className="scrim open" onClick={onClose} />
      <div className="palette open" role="dialog" aria-modal="true" aria-label="Command palette">
        <div className="palette-input">
          <Icon name="search" />
          <input
            ref={input}
            role="combobox"
            aria-expanded="true"
            aria-controls="pal-list"
            aria-autocomplete="list"
            aria-activedescendant={list.length ? `pal-${idx}` : undefined}
            placeholder="Jump to a ticket or page…"
            autoComplete="off"
            value={q}
            onChange={(e) => {
              setQ(e.target.value);
              setIdx(0);
            }}
            onKeyDown={(e) => {
              if (e.key === 'ArrowDown') {
                e.preventDefault();
                setIdx((i) => Math.min(list.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setIdx((i) => Math.max(0, i - 1));
              } else if (e.key === 'Enter') {
                e.preventDefault();
                runAt(idx);
              } else if (e.key === 'Escape') {
                e.preventDefault();
                onClose();
              }
            }}
          />
          <span className="kbd">Esc</span>
        </div>
        <div className="palette-list scroll" id="pal-list" role="listbox">
          {list.length === 0 ? (
            <div className="empty" style={{ margin: 8 }}>
              <Icon name="search" />
              <span>No matches for “{q}”.</span>
            </div>
          ) : (
            list.map((c, i) => {
              const head = c.group !== group ? (group = c.group) : null;
              return (
                <div key={`${c.group}-${c.label}`}>
                  {head && (
                    <div className="palette-group" role="presentation">
                      {head}
                    </div>
                  )}
                  <button
                    type="button"
                    className="palette-item"
                    role="option"
                    id={`pal-${i}`}
                    aria-selected={i === idx}
                    onMouseEnter={() => setIdx(i)}
                    onClick={() => runAt(i)}
                  >
                    <Icon name={c.icon} />
                    <span className="ellipsis">{c.label}</span>
                    {c.hint && <span className="hint">{c.hint}</span>}
                  </button>
                </div>
              );
            })
          )}
        </div>
        <div className="palette-foot">
          <span>
            <span className="kbd">↑</span> <span className="kbd">↓</span> to move
          </span>
          <span>
            <span className="kbd">Enter</span> to open
          </span>
          <span>
            <span className="kbd">Esc</span> to close
          </span>
        </div>
      </div>
    </div>,
    document.body,
  );
}
