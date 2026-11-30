/**
 * Accessible overlays from the prototype: modal dialog, side drawer. Both trap focus, close on Escape and on
 * the scrim, and return focus to the element that opened them. Rendered in a portal.
 */
import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { Icon, type IconName } from './Icon';

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

function useOverlayBehaviour(open: boolean, onClose: () => void, panel: React.RefObject<HTMLElement>) {
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  useEffect(() => {
    if (!open) return;
    const restore = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const t = window.setTimeout(() => {
      const el = panel.current;
      if (!el) return;
      const auto =
        el.querySelector<HTMLElement>('[data-autofocus]') ?? el.querySelector<HTMLElement>(FOCUSABLE);
      auto?.focus();
    }, 30);
    const onKey = (e: KeyboardEvent) => {
      const el = panel.current;
      if (!el) return;
      // only the top-most overlay reacts
      const overlays = document.querySelectorAll('[data-overlay]');
      if (overlays[overlays.length - 1] !== el.closest('[data-overlay]')) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        closeRef.current();
      } else if (e.key === 'Tab') {
        const els = Array.from(el.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(
          (x) => x.offsetParent !== null || x === document.activeElement,
        );
        if (!els.length) return;
        const first = els[0]!;
        const last = els[els.length - 1]!;
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      window.clearTimeout(t);
      document.removeEventListener('keydown', onKey);
      if (restore && restore.isConnected) restore.focus({ preventScroll: true });
    };
  }, [open, panel]);
}

/** Two-frame mount so the prototype's CSS transitions (.open) run. */
function useEnter(open: boolean): boolean {
  const [entered, setEntered] = useState(false);
  useEffect(() => {
    if (!open) {
      setEntered(false);
      return;
    }
    const id = requestAnimationFrame(() => setEntered(true));
    return () => cancelAnimationFrame(id);
  }, [open]);
  return entered;
}

const TONE: Record<string, [string, string]> = {
  info: ['var(--accent-subtle)', 'var(--accent)'],
  ok: ['var(--success-subtle)', 'var(--success)'],
  warn: ['var(--warning-subtle)', 'var(--warning)'],
  bad: ['var(--danger-subtle)', 'var(--danger)'],
  blue: ['var(--blue-subtle)', 'var(--blue)'],
};

export function Modal({
  open,
  title,
  icon = 'info',
  tone = 'info',
  wide,
  onClose,
  children,
  footer,
}: {
  open: boolean;
  title: ReactNode;
  icon?: IconName;
  tone?: keyof typeof TONE;
  wide?: boolean;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
}) {
  const panel = useRef<HTMLDivElement>(null);
  const titleId = useId();
  useOverlayBehaviour(open, onClose, panel);
  const entered = useEnter(open);
  if (!open) return null;
  const [bg, fg] = TONE[tone] ?? TONE.info!;
  return createPortal(
    <div className="modal-wrap" data-overlay>
      <div className={`scrim${entered ? ' open' : ''}`} onClick={onClose} />
      <div
        ref={panel}
        className={`modal${entered ? ' open' : ''}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        style={wide ? { width: 'min(720px, 100%)' } : undefined}
      >
        <div className="modal-head">
          <span className="modal-icon" style={{ background: bg, color: fg }}>
            <Icon name={icon} size="lg" />
          </span>
          <div className="grow">
            <h2 className="modal-title" id={titleId}>
              {title}
            </h2>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close dialog">
            <Icon name="x" />
          </button>
        </div>
        <div className="modal-body">{children}</div>
        {footer && <div className="modal-foot">{footer}</div>}
      </div>
    </div>,
    document.body,
  );
}

export function Drawer({
  open,
  title,
  label,
  side = 'right',
  onClose,
  children,
  footer,
}: {
  open: boolean;
  title?: ReactNode;
  label: string;
  side?: 'right' | 'left';
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
}) {
  const panel = useRef<HTMLElement>(null);
  useOverlayBehaviour(open, onClose, panel);
  const entered = useEnter(open);
  if (!open) return null;
  return createPortal(
    <div data-overlay>
      <div className={`scrim${entered ? ' open' : ''}`} onClick={onClose} />
      <aside
        ref={panel}
        className={`drawer${side === 'left' ? ' left' : ''}${entered ? ' open' : ''}`}
        role="dialog"
        aria-modal="true"
        aria-label={label}
      >
        {title !== undefined && (
          <div className="drawer-head">
            {title}
            <button
              type="button"
              className="icon-btn"
              onClick={onClose}
              aria-label="Close panel"
              style={{ marginLeft: 'auto' }}
            >
              <Icon name="x" />
            </button>
          </div>
        )}
        <div className="drawer-body scroll">{children}</div>
        {footer && <div className="drawer-foot">{footer}</div>}
      </aside>
    </div>,
    document.body,
  );
}
