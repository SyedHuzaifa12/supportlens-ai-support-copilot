import { useState, type FormEvent } from 'react';
import { Icon } from '../components/Icon';
import { useAuth } from './authContext';

/**
 * Permanent-account sign-in: email one-time code (sign-up and sign-in are the same flow) or Google.
 * The browser only ever holds the Supabase *publishable* key; the backend verifies every token itself.
 */
export function SignInPanel() {
  const auth = useAuth();
  const [email, setEmail] = useState('');
  const [code, setCode] = useState('');
  const [sent, setSent] = useState(false);
  const disabled = auth.busy || auth.status === 'misconfigured' || auth.status === 'loading';

  const send = async (e: FormEvent) => {
    e.preventDefault();
    if (await auth.sendEmailCode(email.trim())) setSent(true);
  };
  const verify = async (e: FormEvent) => {
    e.preventDefault();
    await auth.verifyEmailCode(email.trim(), code.trim());
  };

  return (
    <section className="signin" aria-labelledby="signin-title">
      <h2 id="signin-title" className="signin-title">
        Sign in to your workspace
      </h2>
      {!sent ? (
        <form onSubmit={(e) => void send(e)} className="signin-form">
          <label htmlFor="signin-email" className="caption">
            Work email
          </label>
          <div className="signin-row">
            <input
              id="signin-email"
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@company.com"
              className="text-input"
            />
            <button type="submit" className="btn" disabled={disabled || !email.includes('@')}>
              <Icon name="mail" />
              Email me a code
            </button>
          </div>
        </form>
      ) : (
        <form onSubmit={(e) => void verify(e)} className="signin-form">
          <label htmlFor="signin-code" className="caption">
            Enter the code sent to <b>{email}</b>
          </label>
          <div className="signin-row">
            <input
              id="signin-code"
              inputMode="numeric"
              autoComplete="one-time-code"
              required
              value={code}
              onChange={(e) => setCode(e.target.value)}
              className="text-input mono"
              placeholder="123456"
            />
            <button type="submit" className="btn primary" disabled={disabled || code.trim().length < 6}>
              <Icon name="check" />
              Verify
            </button>
          </div>
          <button type="button" className="btn ghost sm" onClick={() => setSent(false)}>
            Use a different email
          </button>
        </form>
      )}
      <div className="signin-or caption">or</div>
      <button type="button" className="btn" onClick={() => void auth.signInWithGoogle()} disabled={disabled}>
        <Icon name="user" />
        Continue with Google
      </button>
    </section>
  );
}
