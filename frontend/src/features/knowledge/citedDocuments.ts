import type { KnowledgeCitation, TicketSummary } from '../../types/api';

export interface CitedDocument {
  documentId: string;
  title: string;
  sourceId: string;
  type: string;
  productVersion: string | null;
  integrationKey: string | null;
  chunks: Map<string, KnowledgeCitation>;
  tickets: Map<string, { ticket: TicketSummary; runId: string }>;
}

/** Group the knowledge citations of the given runs by document. */
export function groupCitedDocuments(
  entries: { ticket: TicketSummary; runId: string; citations: KnowledgeCitation[] }[],
): CitedDocument[] {
  const docs = new Map<string, CitedDocument>();
  for (const e of entries) {
    for (const c of e.citations) {
      let d = docs.get(c.document_id);
      if (!d) {
        d = {
          documentId: c.document_id,
          title: c.document_title,
          sourceId: c.source_id,
          type: c.document_type,
          productVersion: c.product_version ?? null,
          integrationKey: c.integration_key ?? null,
          chunks: new Map(),
          tickets: new Map(),
        };
        docs.set(c.document_id, d);
      }
      if (!d.chunks.has(c.chunk_id)) d.chunks.set(c.chunk_id, c);
      d.tickets.set(e.ticket.id, { ticket: e.ticket, runId: e.runId });
    }
  }
  return [...docs.values()].sort((a, b) => b.tickets.size - a.tickets.size || a.title.localeCompare(b.title));
}
