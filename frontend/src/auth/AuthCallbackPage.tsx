import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Icon } from '../components/Icon';
import { getSupabase } from './supabase';

/** Google OAuth (PKCE) lands here with `?code=`; exchange it for a session, then continue to the workspaces. */
export function AuthCallbackPage() {
  const navigate = useNavigate();
  const [error, setError] = useState<string | null>(null);
  const once = useRef(false);
  useEffect(() => {
    if (once.current) return;
    once.current = true;
    const params = new URLSearchParams(window.location.search);
    const code = params.get('code');
    const supabase = getSupabase();
    if (!code || !supabase) {
      setError(params.get('error_description') ?? 'Sign-in did not complete.');
      return;
    }
    supabase.auth.exchangeCodeForSession(code).then(
      ({ error: e }) => {
        if (e) setError('Sign-in did not complete. Try again.');
        else navigate('/workspaces', { replace: true });
      },
      () => setError('Sign-in did not complete. Try again.'),
    );
  }, [navigate]);
  return (
    <main className="landing" aria-busy={!error}>
      <div className="landing-card">
        <Icon name={error ? 'xCircle' : 'loader'} className={error ? '' : 'spin'} />
        <p className="caption">{error ?? 'Completing sign-in…'}</p>
        {error && (
          <a className="btn sm" href="/">
            Back to sign-in
          </a>
        )}
      </div>
    </main>
  );
}
