/**
 * Supabase session state for the public demo.
 *
 * - "Launch demo" creates (or resumes, if one is stored) a Supabase *anonymous* session.
 * - The access token goes to the backend as a Bearer token on every /api call; the backend verifies it
 *   and decides tenant, role and capabilities itself. Nothing here grants a permission.
 * - A 401 from the API (expired or revoked session) signs out locally and returns to the landing page.
 * - Cached API data is cleared whenever the session changes, so one visitor never sees another's cache.
 *
 * Without Supabase configuration (local development) the provider is inert: status "disabled".
 */
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { Session } from '@supabase/supabase-js';
import { setAuthHooks } from '../api/client';
import { queryCache } from '../hooks/queryCache';
import { authConfig } from './config';
import { AuthContext, type AuthState, type AuthStatus } from './authContext';
import { getSupabase } from './supabase';
import { setWorkspace } from '../workspace/workspace';

function friendly(message: string | undefined): string {
  const m = (message ?? '').toLowerCase();
  if (m.includes('anonymous') && m.includes('disabled'))
    return 'Demo sign-in is not enabled for this deployment yet (anonymous sign-ins are disabled in Supabase).';
  if (m.includes('captcha')) return 'Demo sign-in requires a CAPTCHA that this release does not support yet.';
  if (m.includes('rate limit') || m.includes('too many'))
    return 'Too many demo sign-ins from this network. Try again later.';
  if (m.includes('fetch') || m.includes('network'))
    return 'Cannot reach the sign-in service. Check your connection and try again.';
  return 'Demo sign-in failed. Try again.';
}

function accountError(message: string | undefined, fallback: string): string {
  const m = (message ?? '').toLowerCase();
  if (m.includes('rate limit') || m.includes('too many'))
    return 'Too many attempts. Wait a minute and try again.';
  if (m.includes('expired') || m.includes('invalid'))
    return 'That code is invalid or has expired. Request a new one.';
  if (m.includes('provider is not enabled') || m.includes('unsupported provider'))
    return 'This sign-in method is not enabled for this deployment.';
  if (m.includes('fetch') || m.includes('network'))
    return 'Cannot reach the sign-in service. Check your connection.';
  return fallback;
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const supabase = getSupabase();
  const initial: AuthStatus = !authConfig.enabled
    ? 'disabled'
    : authConfig.problem
      ? 'misconfigured'
      : 'loading';
  const [status, setStatus] = useState<AuthStatus>(initial);
  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState<string | null>(authConfig.problem);
  const [busy, setBusy] = useState(false);
  const lastUser = useRef<string | null>(null);

  const apply = useCallback((next: Session | null) => {
    const user = next?.user.id ?? null;
    if (user !== lastUser.current) {
      // a different (or no) user: the remembered workspace belonged to someone else
      if (lastUser.current !== null) setWorkspace(null);
      queryCache.clear(); // never reuse cached API data across sessions
      lastUser.current = user;
    }
    setSession(next);
    setStatus(next ? 'signed_in' : 'signed_out');
  }, []);

  useEffect(() => {
    if (!supabase) {
      setAuthHooks(null);
      return;
    }
    let active = true;
    setAuthHooks({
      getAccessToken: async () => (await supabase.auth.getSession()).data.session?.access_token ?? null,
      onUnauthorized: () => {
        setError('Your session ended. Sign in again to continue.');
        void supabase.auth.signOut({ scope: 'local' });
      },
    });
    supabase.auth
      .getSession()
      .then(({ data }) => {
        if (active) apply(data.session);
      })
      .catch(() => {
        if (active) apply(null);
      });
    const { data } = supabase.auth.onAuthStateChange((_event, next) => {
      if (active) apply(next);
    });
    return () => {
      active = false;
      data.subscription.unsubscribe();
      setAuthHooks(null);
    };
  }, [supabase, apply]);

  const signInDemo = useCallback(async () => {
    if (!supabase) return;
    setBusy(true);
    setError(null);
    try {
      const { error: e } = await supabase.auth.signInAnonymously();
      if (e) setError(friendly(e.message));
    } catch (e) {
      setError(friendly(e instanceof Error ? e.message : undefined));
    } finally {
      setBusy(false);
    }
  }, [supabase]);

  const wrap = useCallback(
    async (fn: () => Promise<{ error: { message?: string } | null }>, fallback: string): Promise<boolean> => {
      if (!supabase) return false;
      setBusy(true);
      setError(null);
      try {
        const { error: e } = await fn();
        if (e) {
          setError(accountError(e.message, fallback));
          return false;
        }
        return true;
      } catch (e) {
        setError(accountError(e instanceof Error ? e.message : undefined, fallback));
        return false;
      } finally {
        setBusy(false);
      }
    },
    [supabase],
  );

  const sendEmailCode = useCallback(
    (email: string) =>
      wrap(
        () => supabase!.auth.signInWithOtp({ email, options: { shouldCreateUser: true } }),
        'Could not send the sign-in code.',
      ),
    [supabase, wrap],
  );
  const verifyEmailCode = useCallback(
    (email: string, code: string) =>
      wrap(() => supabase!.auth.verifyOtp({ email, token: code, type: 'email' }), 'That code is not valid.'),
    [supabase, wrap],
  );
  const signInWithGoogle = useCallback(async () => {
    await wrap(
      () =>
        supabase!.auth.signInWithOAuth({
          provider: 'google',
          options: { redirectTo: `${window.location.origin}/auth/callback` },
        }),
      'Google sign-in is not available.',
    );
  }, [supabase, wrap]);
  const convertAnonymous = useCallback(
    (email: string) =>
      wrap(() => supabase!.auth.updateUser({ email }), 'Could not start saving your account.'),
    [supabase, wrap],
  );
  const confirmConversion = useCallback(
    (email: string, code: string) =>
      wrap(
        () => supabase!.auth.verifyOtp({ email, token: code, type: 'email_change' }),
        'That code is not valid.',
      ),
    [supabase, wrap],
  );

  const signOut = useCallback(async () => {
    if (!supabase) return;
    setBusy(true);
    try {
      await supabase.auth.signOut();
    } catch {
      await supabase.auth.signOut({ scope: 'local' }).catch(() => undefined);
    } finally {
      setBusy(false);
      apply(null);
    }
  }, [supabase, apply]);

  const value = useMemo<AuthState>(
    () => ({
      status,
      error,
      busy,
      isAnonymous: Boolean(session?.user.is_anonymous),
      email: session && !session.user.is_anonymous ? (session.user.email ?? null) : null,
      signInDemo,
      signOut,
      sendEmailCode,
      verifyEmailCode,
      signInWithGoogle,
      convertAnonymous,
      confirmConversion,
    }),
    [
      status,
      error,
      busy,
      session,
      signInDemo,
      signOut,
      sendEmailCode,
      verifyEmailCode,
      signInWithGoogle,
      convertAnonymous,
      confirmConversion,
    ],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
