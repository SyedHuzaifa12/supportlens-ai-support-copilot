import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { describeError } from '../../api/client';
import { acceptInvitation } from '../../api/saas';
import { Empty } from '../../components/ui';
import { useToast } from '../../components/toastContext';
import { setWorkspace } from '../../workspace/workspace';

/** `/invite#token=…` — the token rides in the URL fragment, which browsers never send to a server. */
export default function InvitePage() {
  const navigate = useNavigate();
  const toast = useToast();
  const [error, setError] = useState<string | null>(null);
  const once = useRef(false);
  useEffect(() => {
    if (once.current) return;
    once.current = true;
    const token = new URLSearchParams(window.location.hash.replace(/^#/, '')).get('token');
    // remove the token from the address bar and history straight away
    window.history.replaceState(null, '', window.location.pathname);
    if (!token) {
      setError('This invitation link is incomplete.');
      return;
    }
    acceptInvitation(token).then(
      ({ organization }) => {
        setWorkspace(organization.organization_id);
        toast('Invitation accepted', `You joined ${organization.name} as ${organization.role}.`, 'ok');
        navigate('/overview', { replace: true });
      },
      (err: unknown) => setError(describeError(err)),
    );
  }, [navigate, toast]);
  return (
    <div className="page scroll">
      {error ? (
        <Empty center title="Invitation not accepted" icon="xCircle">
          {error} Sign in with the email address the invitation was sent to, or ask for a new link.
        </Empty>
      ) : (
        <Empty center title="Accepting the invitation…" icon="loader" />
      )}
    </div>
  );
}
