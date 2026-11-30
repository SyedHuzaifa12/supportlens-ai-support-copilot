/**
 * The one Supabase client (created lazily, only when sign-in is configured).
 *
 * Session persistence and token refresh follow the official client defaults: the session is kept in
 * localStorage and the access token is refreshed automatically before it expires.
 */
import { createClient, type SupabaseClient } from '@supabase/supabase-js';
import { authConfig } from './config';

let client: SupabaseClient | null = null;

export function getSupabase(): SupabaseClient | null {
  if (!authConfig.enabled || authConfig.problem) return null;
  if (!client) {
    client = createClient(authConfig.url, authConfig.publishableKey, {
      // PKCE for the Google redirect; the /auth/callback page exchanges the code itself (automatic URL
      // detection stays off so other callbacks, e.g. Zendesk's ?code=, are never mistaken for Supabase's).
      auth: { persistSession: true, autoRefreshToken: true, detectSessionInUrl: false, flowType: 'pkce' },
    });
  }
  return client;
}
