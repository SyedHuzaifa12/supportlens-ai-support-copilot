/**
 * Phase 5 workspace contracts — mirror backend/app/schemas/saas.py (FastAPI OpenAPI: /openapi.json).
 * Nothing here carries a tenant, role or permission the client could choose: the server derives them.
 */
export type OrgRole = 'owner' | 'admin' | 'agent' | 'viewer';

export interface OrganizationSummary {
  organization_id: string;
  name: string;
  slug: string;
  kind: string;
  plan: string;
  role: OrgRole;
  membership_status: 'active' | 'disabled';
}
export interface OrganizationListResponse {
  organizations: OrganizationSummary[];
  can_create: boolean;
  max_organizations: number;
}
export interface OrganizationDetail {
  organization_id: string;
  name: string;
  slug: string;
  kind: string;
  status: string;
  plan: string;
  data_retention_days: number | null;
  created_at: string;
  role: OrgRole;
  active_members: number;
}
export interface MemberView {
  membership_id: string;
  email: string | null;
  display_name: string | null;
  role: OrgRole;
  status: 'active' | 'disabled';
  joined_at: string;
  is_you: boolean;
}
export interface InvitationView {
  invitation_id: string;
  email: string;
  role: OrgRole;
  created_at: string;
  expires_at: string;
}
export interface InvitationCreated {
  invitation: InvitationView;
  token: string;
  accept_path: string;
  accept_url: string | null;
}
export interface DeletionReport {
  organization_id: string;
  deleted: boolean;
  row_counts: Record<string, number>;
  integration_revocations: string[];
}
export interface AccountDeletionReport {
  deleted: boolean;
  memberships_removed: number;
  identity_provider: string;
}
export interface TicketCreated {
  id: string;
  ticket_ref: string;
  customer_id: string;
}
export interface ImportResult {
  imported: number;
  customers_created: number;
  errors: { row: number; field: string | null; message: string }[];
}
export type DocumentState = 'queued' | 'processing' | 'ready' | 'failed' | 'duplicate';
export interface DocumentView {
  document_id: string;
  title: string;
  document_type: string;
  original_filename: string | null;
  mime_type: string | null;
  size_bytes: number | null;
  state: DocumentState;
  error: string | null;
  chunk_count: number;
  created_at: string;
  ingested_at: string | null;
}
export interface DocumentList {
  items: DocumentView[];
  max_upload_bytes: number;
  allowed_extensions: string[];
}
export interface JobView {
  job_id: string;
  kind: string;
  status: string;
  ticket_id: string | null;
  run_id: string | null;
  attempts: number;
  max_attempts: number;
  cancel_requested: boolean;
  created_at: string;
  finished_at: string | null;
  error: { code: string; message: string } | null;
}
export interface RunEvent {
  attempt: number;
  seq: number;
  node: string;
  status: string;
  duration_ms: number | null;
  created_at: string;
}
export interface UsageResponse {
  plan: string;
  period_start: string;
  resets_at: string;
  limits: Record<string, number>;
  used: Record<string, number>;
  today_by_kind: {
    kind: string;
    records: number;
    quantity: number;
    input_tokens: number;
    output_tokens: number;
  }[];
}
export interface ConnectionView {
  connection_id: string;
  provider: string;
  subdomain: string;
  status: 'pending' | 'connected' | 'error' | 'disconnected';
  scopes: string[];
  created_at: string;
  connected_at: string | null;
  last_sync_at: string | null;
  last_sync_status: string | null;
  last_error_code: string | null;
  last_error_message: string | null;
  tickets_synced: number;
  webhook_configured: boolean;
  webhook_path: string;
  note_write_enabled: boolean;
}
export interface IntegrationsResponse {
  zendesk_configured: boolean;
  connections: ConnectionView[];
}
