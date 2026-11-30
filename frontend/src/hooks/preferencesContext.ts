import { createContext, useContext } from 'react';

export type Theme = 'dark' | 'light';
export type Motion = 'system' | 'reduce';

export interface Prefs {
  theme: Theme;
  setTheme: (t: Theme) => void;
  motion: Motion;
  setMotion: (m: Motion) => void;
}

export const PrefsContext = createContext<Prefs | null>(null);

export function usePreferences(): Prefs {
  const ctx = useContext(PrefsContext);
  if (!ctx) throw new Error('usePreferences must be used inside <PreferencesProvider>');
  return ctx;
}
