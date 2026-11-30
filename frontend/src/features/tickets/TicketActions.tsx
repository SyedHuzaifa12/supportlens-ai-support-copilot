import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { describeError } from '../../api/client';
import { createTicket, importTickets, type NewTicket } from '../../api/saas';
import { Icon } from '../../components/Icon';
import { Modal } from '../../components/overlays';
import { Callout } from '../../components/ui';
import { useToast } from '../../components/toastContext';
import { queryCache } from '../../hooks/queryCache';
import { qk } from '../../hooks/useApiQuery';
import { useIdentity } from '../../hooks/useIdentity';
import type { ImportResult } from '../../types/saas';

const EMPTY: NewTicket = { customer_external_ref: '', subject: '', message: '', priority: 'normal' };

/** "New ticket" and "Import CSV" — only in a customer workspace and only for roles the server allows. */
export function TicketActions() {
  const me = useIdentity();
  const toast = useToast();
  const navigate = useNavigate();
  const [open, setOpen] = useState<'new' | 'import' | null>(null);
  const [form, setForm] = useState<NewTicket>(EMPTY);
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<ImportResult | null>(null);
  const [busy, setBusy] = useState(false);
  if (me.identity?.organization_kind !== 'customer' || !me.identity.capabilities.manage_tickets) return null;

  const set = (k: keyof NewTicket) => (v: string) => setForm((f) => ({ ...f, [k]: v }));
  const create = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      const t = await createTicket({ ...form, ticket_ref: form.ticket_ref?.trim() || undefined });
      queryCache.invalidate(qk.ticketsAll);
      setOpen(null);
      setForm(EMPTY);
      toast('Ticket created', t.ticket_ref, 'ok');
      navigate(`/tickets/${t.id}`);
    } catch (err) {
      toast('Ticket not created', describeError(err), 'bad');
    } finally {
      setBusy(false);
    }
  };
  const upload = async (e: FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    try {
      const r = await importTickets(file);
      setResult(r);
      if (r.imported) {
        queryCache.invalidate(qk.ticketsAll);
        toast('Import complete', `${r.imported} tickets imported.`, 'ok');
      }
    } catch (err) {
      toast('Import refused', describeError(err), 'bad');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page-actions">
      <button type="button" className="btn" onClick={() => setOpen('import')}>
        <Icon name="arrowU" />
        Import CSV
      </button>
      <button type="button" className="btn primary" onClick={() => setOpen('new')}>
        <Icon name="pencil" />
        New ticket
      </button>
      <Modal open={open === 'new'} title="New ticket" icon="inbox" onClose={() => setOpen(null)} wide>
        <form className="saas-stack" onSubmit={(e) => void create(e)}>
          <div className="form-grid">
            <div className="field">
              <label htmlFor="nt-cust">Customer reference</label>
              <input
                id="nt-cust"
                className="text-input"
                required
                pattern="[A-Za-z0-9._:-]{1,100}"
                value={form.customer_external_ref}
                onChange={(e) => set('customer_external_ref')(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="nt-cname">Customer name (new customers)</label>
              <input
                id="nt-cname"
                className="text-input"
                value={form.customer_name ?? ''}
                onChange={(e) => set('customer_name')(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="nt-prio">Priority</label>
              <select
                id="nt-prio"
                className="select"
                value={form.priority}
                onChange={(e) => set('priority')(e.target.value)}
              >
                {['low', 'normal', 'high', 'urgent'].map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </div>
          </div>
          <div className="field">
            <label htmlFor="nt-subj">Subject</label>
            <input
              id="nt-subj"
              className="text-input"
              required
              minLength={3}
              maxLength={250}
              value={form.subject}
              onChange={(e) => set('subject')(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="nt-msg">Customer message</label>
            <textarea
              id="nt-msg"
              className="text-area"
              required
              minLength={3}
              maxLength={20000}
              value={form.message}
              onChange={(e) => set('message')(e.target.value)}
            />
          </div>
          <div className="row">
            <span className="grow" />
            <button type="submit" className="btn primary" disabled={busy}>
              Create ticket
            </button>
          </div>
        </form>
      </Modal>
      <Modal
        open={open === 'import'}
        title="Import tickets from CSV"
        icon="arrowU"
        onClose={() => {
          setOpen(null);
          setResult(null);
        }}
      >
        <form className="saas-stack" onSubmit={(e) => void upload(e)}>
          <p className="caption">
            Columns:{' '}
            <span className="mono">ticket_ref, customer_ref, customer_name, subject, message, priority</span>{' '}
            (customer_ref, subject and message required). Up to 500 rows / 1 MB. If any row is invalid nothing
            is imported.
          </p>
          <input
            type="file"
            accept=".csv,text/csv"
            aria-label="CSV file"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          {result && result.errors.length > 0 && (
            <Callout tone="bad">
              Nothing was imported. Fix these rows:
              <ul>
                {result.errors.map((er) => (
                  <li key={`${er.row}-${er.field}`}>
                    Row {er.row}
                    {er.field ? ` (${er.field})` : ''}: {er.message}
                  </li>
                ))}
              </ul>
            </Callout>
          )}
          <div className="row">
            <span className="grow" />
            <button type="submit" className="btn primary" disabled={busy || !file}>
              Import
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
