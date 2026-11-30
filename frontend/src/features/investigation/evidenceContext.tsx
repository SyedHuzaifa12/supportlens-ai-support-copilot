import { createContext, useContext } from 'react';
import type { Ledger } from '../../lib/evidence';
import type { AnalysisRunResponse } from '../../types/api';

export interface EvidenceCtx {
  run: AnalysisRunResponse;
  ledger: Ledger;
  selectedId: string | null;
  openSource: (evidenceId: string) => void;
}

export const EvidenceContext = createContext<EvidenceCtx | null>(null);

export function useEvidence(): EvidenceCtx {
  const ctx = useContext(EvidenceContext);
  if (!ctx) throw new Error('useEvidence must be used inside the investigation workspace');
  return ctx;
}
