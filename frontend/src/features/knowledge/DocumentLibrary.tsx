import { useEffect, useRef, useState, type FormEvent } from 'react';
import { describeError } from '../../api/client';
import { deleteDocument, listDocuments, uploadDocument } from '../../api/saas';
import { Icon } from '../../components/Icon';
import { Badge, Callout, Empty, ErrorState, SkeletonBlock } from '../../components/ui';
import { useToast } from '../../components/toastContext';
import { queryCache } from '../../hooks/queryCache';
import { qk, useApiQuery } from '../../hooks/useApiQuery';
import { useIdentity } from '../../hooks/useIdentity';
import { fmtN, fmtTime } from '../../lib/format';
import type { Tone } from '../../lib/labels';
import type { DocumentState } from '../../types/saas';

const STATE: Record<DocumentState, { tone: Tone; label: string }> = {
  queued: { tone: 'b-steel', label: 'Queued' },
  processing: { tone: 'b-run', label: 'Processing' },
  ready: { tone: 'b-ok', label: 'Ready' },
  failed: { tone: 'b-bad', label: 'Failed' },
  duplicate: { tone: 'b-warn', label: 'Duplicate' },
};
const TYPES = ['runbook', 'policy', 'faq', 'known_issue', 'release_note'];

/** The workspace's own documents (never the demo corpus): upload, processing state, deletion. */
export function DocumentLibrary() {
  const me = useIdentity();
  const toast = useToast();
  const docs = useApiQuery(qk.documents, (s) => listDocuments(s));
  const canWrite = me.identity?.capabilities.manage_knowledge === true;
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState('');
  const [type, setType] = useState('runbook');
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  // poll while anything is still queued/processing (real persisted state from the worker)
  const pending = docs.data?.items.some((d) => d.state === 'queued' || d.state === 'processing') ?? false;
  useEffect(() => {
    if (!pending) return;
    const t = window.setInterval(() => queryCache.invalidate(qk.documents), 3_000);
    return () => window.clearInterval(t);
  }, [pending]);

  const max = docs.data?.max_upload_bytes ?? 0;
  const allowed = docs.data?.allowed_extensions ?? ['.md', '.markdown', '.txt'];
  const ext = file ? `.${file.name.split('.').pop()?.toLowerCase() ?? ''}` : '';
  const precheck =
    file && !allowed.includes(ext)
      ? `Only ${allowed.join(', ')} files are accepted.`
      : file && max && file.size > max
        ? `The file is larger than ${fmtN(max)} bytes.`
        : null;

  const upload = async (e: FormEvent) => {
    e.preventDefault();
    if (!file || precheck) return;
    setBusy(true);
    try {
      await uploadDocument(file, title.trim() || file.name, type);
      toast('Uploaded', 'Processing has been queued.', 'ok');
      setFile(null);
      setTitle('');
      if (input.current) input.current.value = '';
      queryCache.invalidate(qk.documents);
    } catch (err) {
      toast('Upload refused', describeError(err), 'bad');
    } finally {
      setBusy(false);
    }
  };
  const remove = async (id: string) => {
    try {
      await deleteDocument(id);
      queryCache.invalidate(qk.documents);
      toast(
        'Document deleted',
        'Its chunks and embeddings were removed; it can no longer be retrieved.',
        'ok',
      );
    } catch (err) {
      toast('Not deleted', describeError(err), 'bad');
    }
  };

  return (
    <section className="pane" aria-labelledby="doclib-title">
      <div className="pane-head">
        <span className="pane-title" id="doclib-title">
          Workspace documents
        </span>
      </div>
      <div className="pane-body saas-stack">
        <p className="caption">
          Analyses in this workspace retrieve only from these documents — never from the demo corpus or
          another organization.
        </p>
        {canWrite ? (
          <form className="form-grid" onSubmit={(e) => void upload(e)}>
            <div className="field">
              <label htmlFor="doc-file">File ({allowed.join(', ')})</label>
              <input
                ref={input}
                id="doc-file"
                type="file"
                accept={allowed.join(',')}
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
            </div>
            <div className="field">
              <label htmlFor="doc-title">Title</label>
              <input
                id="doc-title"
                className="text-input"
                maxLength={250}
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder={file?.name ?? 'Connector runbook'}
              />
            </div>
            <div className="field">
              <label htmlFor="doc-type">Type</label>
              <select id="doc-type" className="select" value={type} onChange={(e) => setType(e.target.value)}>
                {TYPES.map((t) => (
                  <option key={t} value={t}>
                    {t.replace('_', ' ')}
                  </option>
                ))}
              </select>
            </div>
            <button type="submit" className="btn primary" disabled={busy || !file || Boolean(precheck)}>
              <Icon name={busy ? 'loader' : 'arrowU'} className={busy ? 'spin' : ''} />
              Upload
            </button>
          </form>
        ) : (
          <Callout tone="info">Admins and owners can add documents.</Callout>
        )}
        {precheck && <Callout tone="warn">{precheck}</Callout>}
        {docs.status === 'loading' && <SkeletonBlock lines={2} />}
        {docs.status === 'error' && <ErrorState error={docs.error} onRetry={docs.refetch} what="documents" />}
        {docs.data && docs.data.items.length === 0 && (
          <Empty title="No documents yet" icon="book">
            Upload Markdown or text runbooks, FAQs and policies.
          </Empty>
        )}
        {docs.data && docs.data.items.length > 0 && (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Title</th>
                  <th>Type</th>
                  <th>State</th>
                  <th className="num">Chunks</th>
                  <th>Uploaded</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {docs.data.items.map((d) => (
                  <tr key={d.document_id}>
                    <td>
                      {d.title}
                      <div className="caption mono">{d.original_filename}</div>
                    </td>
                    <td>{d.document_type.replace('_', ' ')}</td>
                    <td>
                      <Badge tone={STATE[d.state].tone} spin={d.state === 'processing'}>
                        {STATE[d.state].label}
                      </Badge>
                      {d.error && <div className="caption">{d.error}</div>}
                    </td>
                    <td className="num">{d.chunk_count}</td>
                    <td>{fmtTime(d.created_at)}</td>
                    <td>
                      {canWrite && (
                        <button
                          type="button"
                          className="btn sm ghost"
                          onClick={() => void remove(d.document_id)}
                        >
                          Delete
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}
