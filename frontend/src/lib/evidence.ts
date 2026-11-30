/**
 * The run's evidence ledger as the UI shows it. Backend evidence ids are long (`sync_event:<uuid>`,
 * `kb:<chunk uuid>`), so each item gets a short display alias in ledger order: E1… for customer/operational
 * evidence and K1… for knowledge citations, exactly as returned. The alias is presentation only; the full id
 * is always available (title, inspector). An id cited by the model but absent from the ledger is reported as
 * such, never silently dropped.
 */
import type { AnalysisRunResponse, EvidenceReference, KnowledgeCitation } from '../types/api';

export type LedgerItem =
  | { kind: 'customer'; alias: string; id: string; ref: EvidenceReference }
  | { kind: 'knowledge'; alias: string; id: string; ref: KnowledgeCitation };

export interface Ledger {
  items: LedgerItem[];
  byId: Map<string, LedgerItem>;
  customer: LedgerItem[];
  knowledge: LedgerItem[];
}

export function buildLedger(
  run: Pick<AnalysisRunResponse, 'customer_evidence' | 'knowledge_citations'>,
): Ledger {
  const customer: LedgerItem[] = run.customer_evidence.map((ref, i) => ({
    kind: 'customer',
    alias: `E${i + 1}`,
    id: ref.evidence_id,
    ref,
  }));
  const seen = new Set(customer.map((c) => c.id));
  const knowledge: LedgerItem[] = [];
  run.knowledge_citations.forEach((ref) => {
    // A KNOWLEDGE_CHUNK may also appear in customer_evidence; keep the first occurrence only.
    if (seen.has(ref.evidence_id)) return;
    seen.add(ref.evidence_id);
    knowledge.push({ kind: 'knowledge', alias: `K${knowledge.length + 1}`, id: ref.evidence_id, ref });
  });
  const items = [...customer, ...knowledge];
  return { items, byId: new Map(items.map((i) => [i.id, i])), customer, knowledge };
}

export function ledgerTitle(item: LedgerItem): string {
  return item.kind === 'knowledge' ? item.ref.document_title : item.ref.source_label;
}

export function ledgerExcerpt(item: LedgerItem): string {
  return item.ref.excerpt;
}

/** Where the run cites an evidence id (for "Cited in this run" in the source inspector). */
export function citedBy(run: AnalysisRunResponse, id: string): { where: string; text: string }[] {
  const out: { where: string; text: string }[] = [];
  const d = run.diagnosis;
  if (d) {
    d.confirmed_facts.forEach(
      (f) =>
        f.evidence_ids.includes(id) && out.push({ where: 'Diagnosis · confirmed fact', text: f.statement }),
    );
    d.hypotheses.forEach((h) => {
      if (h.evidence_ids.includes(id)) out.push({ where: 'Diagnosis · hypothesis', text: h.title });
      if (h.contrary_evidence_ids.includes(id))
        out.push({ where: 'Diagnosis · contrary evidence', text: h.title });
    });
  }
  if (run.resolution?.cited_evidence_ids.includes(id)) {
    out.push({ where: 'Resolution', text: run.resolution.resolution_summary });
  }
  return out;
}

/** Every evidence id the run cites anywhere, for the "unknown citation" check. */
export function allCitedIds(run: AnalysisRunResponse): string[] {
  const ids: string[] = [];
  const d = run.diagnosis;
  if (d) {
    d.confirmed_facts.forEach((f) => ids.push(...f.evidence_ids));
    d.hypotheses.forEach((h) => ids.push(...h.evidence_ids, ...h.contrary_evidence_ids));
  }
  if (run.resolution) ids.push(...run.resolution.cited_evidence_ids);
  return [...new Set(ids)];
}
