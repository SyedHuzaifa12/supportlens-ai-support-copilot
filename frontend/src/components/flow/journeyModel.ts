import type { JourneyId } from './JourneyDiagram';

/** The ticket journey, in order (shared by the Architecture page and the investigation workspace). */
export const FLOW_ORDER: JourneyId[] = [
  'intake',
  'triage',
  'evidence',
  'knowledge',
  'diagnosis',
  'critic',
  'resolution',
  'verifier',
  'finalizer',
  'human',
];
