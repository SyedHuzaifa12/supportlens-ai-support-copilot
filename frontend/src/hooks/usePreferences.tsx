import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { PrefsContext, type Motion, type Theme } from './preferencesContext';

function read<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  try {
    const v = localStorage.getItem(key);
    return v !== null && (allowed as readonly string[]).includes(v) ? (v as T) : fallback;
  } catch {
    return fallback;
  }
}
function write(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // storage unavailable (private mode, blocked): the preference just isn't remembered
  }
}

/** Theme and motion are per-viewer conveniences (localStorage), applied as data attributes on <html>. */
export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(() =>
    read('supportlens.theme', ['dark', 'light'] as const, 'dark'),
  );
  const [motion, setMotionState] = useState<Motion>(() =>
    read('supportlens.motion', ['system', 'reduce'] as const, 'system'),
  );
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  useEffect(() => {
    document.documentElement.dataset.motion = motion;
  }, [motion]);
  const setTheme = useCallback((t: Theme) => {
    setThemeState(t);
    write('supportlens.theme', t);
  }, []);
  const setMotion = useCallback((m: Motion) => {
    setMotionState(m);
    write('supportlens.motion', m);
  }, []);
  const value = useMemo(() => ({ theme, setTheme, motion, setMotion }), [theme, setTheme, motion, setMotion]);
  return <PrefsContext.Provider value={value}>{children}</PrefsContext.Provider>;
}
