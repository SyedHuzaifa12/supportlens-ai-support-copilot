import { render } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, useLocation } from 'react-router-dom';
import { AppRoutes, Providers } from '../app/App';
import { completedRun, failedRun, runSummaries, ticketDetail, ticketSummaries } from './fixtures';
import { json, type Handler } from './mockApi';

export let currentLocation = '';
function LocationProbe() {
  const loc = useLocation();
  currentLocation = `${loc.pathname}${loc.search}`;
  return null;
}

export function renderAt(path: string) {
  const user = userEvent.setup();
  const utils = render(
    <MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <Providers>
        <AppRoutes />
        <LocationProbe />
      </Providers>
    </MemoryRouter>,
  );
  return { user, ...utils };
}

/** Default happy-path routes; tests override individual entries. */
export function baseRoutes(): Record<string, Handler> {
  return {
    'GET /health': () => json({ status: 'ok', service: 'supportlens' }),
    'GET /ready': () =>
      json({ status: 'ready', service: 'supportlens', checks: [{ name: 'database', status: 'ok' }] }),
    'GET /api/v1/tickets': () => json({ items: ticketSummaries, limit: 50, offset: 0 }),
    'GET /api/v1/tickets/:id': (r) => json(ticketDetail(r.path.split('/')[4])),
    'GET /api/v1/tickets/:id/runs': (r) => {
      const id = r.path.split('/')[4];
      return json({ ticket_id: id, limit: 20, runs: id === ticketSummaries[0]!.id ? runSummaries : [] });
    },
    'GET /api/v1/runs/:id': (r) => {
      const id = r.path.split('/')[4];
      return json(id === runSummaries[1]!.run_id ? failedRun() : completedRun());
    },
    'GET /api/v1/runs/:id/audit': (r) => json({ run_id: r.path.split('/')[4], events: [] }),
    'GET /api/v1/runs/:id/actions': (r) => json({ run_id: r.path.split('/')[4], actions: [] }),
  };
}
