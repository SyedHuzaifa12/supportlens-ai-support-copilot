import { createContext, useContext } from 'react';

/** disabled = no Supabase configuration (local development); the app runs without a sign-in gate. */
export type AuthStatus = 'disabled' | 'misconfigured' | 'loading' | 'signed_out' | 'signed_in';

export interface AuthState {
  status: AuthStatus;
  error: string | null;
  busy: boolean;
  isAnonymous: boolean;
  /** Verified email of a permanent session (display only; the server never trusts it from here). */
  email: string | null;
  signInDemo: () => Promise<void>;
  signOut: () => Promise<void>;
  /** Permanent accounts: email one-time code (sign-up and sign-in are the same flow). */
  sendEmailCode: (email: string) => Promise<boolean>;
  verifyEmailCode: (email: string, code: string) => Promise<boolean>;
  signInWithGoogle: () => Promise<void>;
  /** Anonymous demo session -> permanent account (Supabase updateUser + email confirmation code). */
  convertAnonymous: (email: string) => Promise<boolean>;
  confirmConversion: (email: string, code: string) => Promise<boolean>;
}

const noop = async () => undefined;

export const AuthContext = createContext<AuthState>({
  status: 'disabled',
  error: null,
  busy: false,
  isAnonymous: false,
  email: null,
  signInDemo: noop,
  signOut: noop,
  sendEmailCode: async () => false,
  verifyEmailCode: async () => false,
  signInWithGoogle: noop,
  convertAnonymous: async () => false,
  confirmConversion: async () => false,
});

export function useAuth(): AuthState {
  return useContext(AuthContext);
}
