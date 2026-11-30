/**
 * Toasts announce *server-confirmed* outcomes only (never optimistic success). aria-live polite.
 */
import { useCallback, useMemo, useRef, useState, type ReactNode } from 'react';
import { ToastContext, type ToastTone } from './toastContext';
import { Icon, type IconName } from './Icon';

interface ToastItem {
  id: number;
  title: string;
  body?: string;
  tone: ToastTone;
}

const ICON: Record<ToastTone, IconName> = { ok: 'checkCircle', warn: 'alert', bad: 'xCircle', info: 'info' };

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const seq = useRef(0);
  const dismiss = useCallback((id: number) => setItems((xs) => xs.filter((x) => x.id !== id)), []);
  const push = useCallback(
    (title: string, body?: string, tone: ToastTone = 'ok') => {
      seq.current += 1;
      const id = seq.current;
      setItems((xs) => [...xs.slice(-3), { id, title, body, tone }]);
      window.setTimeout(() => dismiss(id), 6500);
    },
    [dismiss],
  );
  const value = useMemo(() => push, [push]);
  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="toasts" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} className={`toast ${t.tone}`} role="status">
            <span className="t-ico">
              <Icon name={ICON[t.tone]} />
            </span>
            <div className="grow">
              <div className="t-title">{t.title}</div>
              {t.body && <div className="t-body">{t.body}</div>}
            </div>
            <button
              type="button"
              className="icon-btn sm"
              onClick={() => dismiss(t.id)}
              aria-label="Dismiss notification"
            >
              <Icon name="x" size="sm" />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}
