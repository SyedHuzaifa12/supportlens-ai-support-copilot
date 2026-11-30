# Archived Streamlit placeholder

The Day 1 UI: a 31-line page that only checks `GET /ready` on the API. It was replaced as the planned UI
by a static React + Vite + TypeScript app (Day 5, see [ADR-0001](../../docs/adr/0001-react-vite-netlify-frontend.md))
because Streamlit is a Python server and cannot be hosted on Netlify.

It is kept, not deleted, so no work is silently lost. It is **not** wired into `docker-compose.yml`, any
deployment or any build, and holds no secrets. Delete this folder when the React app replaces it.

```bash
docker build -t supportlens-legacy-ui frontend/legacy_streamlit
docker run --rm -p 8501:8501 -e API_BASE_URL=http://host.docker.internal:8001 supportlens-legacy-ui
```

`requirements.in` / `requirements.lock` are its own hash-pinned dependencies (Streamlit + httpx only).
