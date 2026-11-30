import { getUsage } from '../../api/saas';
import { Callout, Empty, ErrorState, SkeletonBlock } from '../../components/ui';
import { qk, useApiQuery } from '../../hooks/useApiQuery';
import { fmtN, fmtTime } from '../../lib/format';
import { useWorkspaceId } from '../../workspace/workspace';

const LABELS: Record<string, string> = {
  daily_analyses: 'Analyses today',
  daily_tokens: 'Model tokens today (provider-reported)',
  max_concurrent_jobs: 'Analyses in progress',
  max_documents: 'Documents',
  max_storage_bytes: 'Document storage (bytes)',
  max_members: 'Active members',
};

/** Today's usage against the plan limits — the same numbers the server enforces before any work starts. */
export default function UsagePage() {
  const workspace = useWorkspaceId();
  const usage = useApiQuery(workspace ? qk.usage : null, (s) => getUsage(s));
  if (!workspace)
    return (
      <div className="page scroll">
        <Empty center title="No workspace selected" icon="gauge" />
      </div>
    );
  return (
    <div className="page scroll view-enter">
      <div className="page-head">
        <div>
          <h1 className="page-title">Usage</h1>
          <p className="page-sub">
            {usage.data
              ? `Plan ${usage.data.plan} · UTC day resets ${fmtTime(usage.data.resets_at)}`
              : 'Plan limits and metered usage'}
          </p>
        </div>
      </div>
      <div className="saas-stack">
        {usage.status === 'loading' && <SkeletonBlock lines={4} />}
        {usage.status === 'error' && <ErrorState error={usage.error} onRetry={usage.refetch} what="usage" />}
        {usage.data && (
          <section className="pane">
            <div className="pane-body">
              {Object.entries(LABELS).map(([key, label]) => {
                const used = usage.data?.used[key] ?? 0;
                const limit = usage.data?.limits[key] ?? 0;
                const pct = limit > 0 ? Math.min(100, Math.round((used / limit) * 100)) : 0;
                return (
                  <div key={key} className="usage-row">
                    <div className="row">
                      <span>{label}</span>
                      <span className="mono">
                        {fmtN(used)} / {limit > 0 ? fmtN(limit) : 'not included'}
                      </span>
                    </div>
                    <div
                      className="meter"
                      role="meter"
                      aria-label={label}
                      aria-valuemin={0}
                      aria-valuemax={limit}
                      aria-valuenow={used}
                    >
                      <i style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        )}
        {usage.data && (
          <Callout tone="info">
            Token counts are exactly what the model provider reported for each call; a run that stopped
            without a report is counted as an analysis with unavailable tokens, never an estimate. Limits are
            enforced on the server before an analysis is queued and again before every model call.
          </Callout>
        )}
      </div>
    </div>
  );
}
