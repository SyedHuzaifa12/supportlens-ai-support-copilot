import '@testing-library/jest-dom/vitest';
import { cleanup } from '@testing-library/react';
import { afterEach, beforeEach, vi } from 'vitest';
import { resetAnalyses } from '../hooks/analysisStore';
import { queryCache } from '../hooks/queryCache';

// jsdom lacks these browser APIs used by the layout code.
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver ??= ResizeObserverStub as unknown as typeof ResizeObserver;
Element.prototype.scrollIntoView ??= function scrollIntoView() {};
window.scrollTo ??= () => {};

beforeEach(() => {
  queryCache.clear();
  resetAnalyses();
  try {
    localStorage.clear();
  } catch {
    // ignore
  }
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
