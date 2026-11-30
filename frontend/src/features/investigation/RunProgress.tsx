import { useEffect, useState } from 'react';
import { describeError } from '../../api/client';
import { cancelJob, getRunEvents, listIntegrations, postZendeskNote } from '../../api/saas';
import { Icon } from '../../components/Icon';
import { Modal } from '../../components/overlays';
import { Callout } from '../../components/ui';
import { useToast } from '../../components/toastContext';
import { queryCache } from '../../hooks/queryCache';
import { qk, useApiQuery } from '../../hooks/useApiQuery';
import { useIdentity } from '../../hooks/useIdentity';
import { fmtMs } from '../../lib/format';
import { nodeInfo } from '../../lib/labels';

/**
 * Progress of an active run, from the nodes the server has *persisted as finished* (run_events) — never a
 * simulated progress bar. Cancellation stops a queued run at once, and a running one at the next node boundary
 * (a model call already in flight is not interrupted; the copy says so).
 */
export function RunProgress({ runId, jobId }: { runId: string; jobId?: string | null }) {
  const events = useApiQuery(qk.runEvents(runId), (s) => getRunEvents(runId, s));
  const me = useIdentity();
  const toast = useToast();
  const [cancelling, setCancelling] = useState(false);
  useEffect(() => {
    const t = window.setInterval(() => queryCache.invalidate(qk.runEvents(runId)), 2_500);
    return () => window.clearInterval(t);
  }, [runId]);
  const list = events.data?.events ?? [];
  const cancel = async () => {
    if (!jobId) return;
    setCancelling(true);
    try {
      const job = await cancelJob(jobId);
      toast(
        job.status === 'cancelled' ? 'Analysis cancelled' : 'Cancellation requested',
        job.status === 'cancelled' ? undefined : 'It stops after the step that is running now.',
        'ok',
      );
      queryCache.invalidate(qk.run(runId));
    } catch (err) {
      toast('Not cancelled', describeError(err), 'bad');
    } finally {
      setCancelling(false);
    }
  };
  return (
    <div>
      {list.length === 0 ? (
        <p className="caption">Waiting for a worker to start this analysis…</p>
      ) : (
        <ul className="progress-list" aria-label="Completed steps">
          {list.map((e) => (
            <li key={`${e.attempt}-${e.seq}`}>
              <Icon name={e.status === 'failed' ? 'xCircle' : 'checkCircle'} size="sm" />
              <span>{nodeInfo(e.node).name}</span>
              <span className="caption mono">{fmtMs(e.duration_ms)}</span>
              {e.attempt > 1 && <span className="caption">attempt {e.attempt}</span>}
            </li>
          ))}
        </ul>
      )}
      {jobId && me.identity?.capabilities.start_analysis && (
        <button type="button" className="btn sm ghost" onClick={() => void cancel()} disabled={cancelling}>
          <Icon name="ban" size="sm" />
          Cancel analysis
        </button>
      )}
    </div>
  );
}

/** D-3: post the reviewed draft to the Zendesk ticket as an INTERNAL note, after explicit confirmation. */
export function ZendeskNoteButton({ runId, source }: { runId: string; source: string | undefined }) {
  const me = useIdentity();
  const toast = useToast();
  const inWorkspace = me.identity?.organization_kind === 'customer';
  const integrations = useApiQuery(inWorkspace && source === 'zendesk' ? qk.integrations : null, (s) =>
    listIntegrations(s),
  );
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [key] = useState(() => `note-${runId.slice(0, 8)}-${Date.now().toString(36)}`);
  const conn = integrations.data?.connections.find((c) => c.status === 'connected');
  if (!inWorkspace || source !== 'zendesk' || !conn?.note_write_enabled) return null;
  if (!me.identity?.permissions?.includes('integrations.write_note')) return null;
  const post = async () => {
    setBusy(true);
    try {
      const r = await postZendeskNote(runId, key);
      toast('Internal note posted', r.idempotent_replay ? 'It had already been posted.' : undefined, 'ok');
      setOpen(false);
    } catch (err) {
      toast('Note not posted', describeError(err), 'bad');
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <button type="button" className="btn sm" onClick={() => setOpen(true)}>
        <Icon name="send" size="sm" />
        Post draft to Zendesk as internal note
      </button>
      <Modal
        open={open}
        title="Post an internal note to Zendesk?"
        icon="send"
        tone="warn"
        onClose={() => setOpen(false)}
        footer={
          <>
            <button type="button" className="btn" onClick={() => setOpen(false)}>
              Cancel
            </button>
            <button type="button" className="btn primary" onClick={() => void post()} disabled={busy}>
              Post internal note
            </button>
          </>
        }
      >
        <Callout tone="info">
          The reviewed summary and suggested reply are added to the Zendesk ticket as a{' '}
          <b>private internal note</b>. Nothing is sent to the customer. This is recorded in the audit trail
          and can happen only once per analysis.
        </Callout>
      </Modal>
    </>
  );
}
