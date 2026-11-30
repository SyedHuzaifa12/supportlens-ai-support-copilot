import { BrowserRouter, Navigate, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { AuthCallbackPage } from '../auth/AuthCallbackPage';
import IntegrationsPage, { ZendeskCallbackPage } from '../features/workspace/IntegrationsPage';
import InvitePage from '../features/workspace/InvitePage';
import SettingsPage from '../features/workspace/SettingsPage';
import UsagePage from '../features/workspace/UsagePage';
import WorkspacesPage from '../features/workspace/WorkspacesPage';
import { AuthProvider } from '../auth/AuthProvider';
import { useAuth } from '../auth/authContext';
import { AuthSplash, LandingPage } from '../auth/LandingPage';
import { ToastProvider } from '../components/toast';
import { Empty } from '../components/ui';
import { PreferencesProvider } from '../hooks/usePreferences';
import ArchitecturePage from '../features/architecture/ArchitecturePage';
import AuditPage from '../features/audit/AuditPage';
import EvaluationPage from '../features/evaluation/EvaluationPage';
import InvestigationPage from '../features/investigation/InvestigationPage';
import KnowledgePage from '../features/knowledge/KnowledgePage';
import OverviewPage from '../features/overview/OverviewPage';
import TicketsPage from '../features/tickets/TicketsPage';
import { AppShell } from './AppShell';

function NotFound() {
  const navigate = useNavigate();
  return (
    <div className="page scroll">
      <Empty
        center
        title="Page not found"
        icon="search"
        action={
          <button type="button" className="btn sm" onClick={() => navigate('/overview')}>
            Go to Overview
          </button>
        }
      >
        This address doesn’t match a SupportLens screen.
      </Empty>
    </div>
  );
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<Navigate to="/overview" replace />} />
        <Route path="overview" element={<OverviewPage />} />
        <Route path="tickets" element={<TicketsPage />} />
        <Route path="tickets/:ticketId" element={<InvestigationPage />} />
        <Route path="knowledge" element={<KnowledgePage />} />
        <Route path="audit" element={<AuditPage />} />
        <Route path="architecture" element={<ArchitecturePage />} />
        <Route path="evaluation" element={<EvaluationPage />} />
        <Route path="workspaces" element={<WorkspacesPage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route path="integrations" element={<IntegrationsPage />} />
        <Route path="integrations/zendesk/callback" element={<ZendeskCallbackPage />} />
        <Route path="usage" element={<UsagePage />} />
        <Route path="invite" element={<InvitePage />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}

/** With Supabase sign-in configured, nothing behind it renders (or calls the API) until a session exists. */
export function AuthGate({ children }: { children: React.ReactNode }) {
  const { status } = useAuth();
  const location = useLocation();
  // the OAuth return page must render before (and in order to create) a session
  if (location.pathname === '/auth/callback' && status !== 'disabled') return <AuthCallbackPage />;
  if (status === 'disabled' || status === 'signed_in') return <>{children}</>;
  if (status === 'loading') return <AuthSplash />;
  return <LandingPage />;
}

export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <PreferencesProvider>
      <ToastProvider>{children}</ToastProvider>
    </PreferencesProvider>
  );
}

export default function App() {
  return (
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <Providers>
        <AuthProvider>
          <AuthGate>
            <AppRoutes />
          </AuthGate>
        </AuthProvider>
      </Providers>
    </BrowserRouter>
  );
}
