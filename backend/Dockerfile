# syntax=docker/dockerfile:1
# Backend image. The build context is THIS directory (backend/): nothing outside it is read, so the
# same file builds locally (docker compose, context ./backend) and on Render (Root Directory
# `backend`, Dockerfile `./Dockerfile`, build context `.`).
# Base pinned by digest (python:3.12-slim as verified for the public demo release, 2026-11-29) so every
# build - local or Render - starts from the same bytes. Update deliberately: bump the digest, rebuild, re-test.
FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_RETRIES=10 \
    PIP_DEFAULT_TIMEOUT=60 \
    PYTHONPATH=/app

WORKDIR /app

# Every dependency is hash-locked and installed in --require-hashes mode: pip refuses any package
# whose hash is not in the lock file, and nothing unpinned is installed at build time. One layer per
# lock so the heavy, rarely-changing ones stay cached (see requirements/README.md).
COPY requirements/api.lock requirements/api.lock
RUN pip install --require-hashes -r requirements/api.lock

# Groq + Gemini SDKs and LangGraph (compiled against api.lock).
COPY requirements/agents.lock requirements/agents.lock
RUN pip install --require-hashes -r requirements/agents.lock

# RAG: sentence-transformers, rank-bm25, numpy and CPU-only PyTorch (the lock file names the PyTorch
# CPU index itself; the default Linux wheel would add several GB of unused CUDA libraries).
# Models are never baked into the image or downloaded at build/request time.
COPY requirements/rag.lock requirements/rag.lock
RUN pip install --require-hashes -r requirements/rag.lock

# Supabase JWT verification (PyJWT; its crypto backend is already in agents.lock). A separate,
# tiny layer after the PyTorch one so it never invalidates the heavy cached layers above.
COPY requirements/auth.lock requirements/auth.lock
RUN pip install --require-hashes --no-deps -r requirements/auth.lock

# Optional tracing SDK, off by default: --build-arg INSTALL_OBSERVABILITY=true
ARG INSTALL_OBSERVABILITY=false
COPY requirements/observability.lock requirements/observability.lock
RUN if [ "$INSTALL_OBSERVABILITY" = "true" ]; then \
      pip install --require-hashes -r requirements/observability.lock; \
    fi

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 supportlens

# Hugging Face model cache. The local compose stack mounts the persistent `hf_cache` volume here;
# elsewhere set HF_HOME to a persistent, writable path (Render: a disk mounted under /var/data).
# Populate it once with `python -m app.rag.models prefetch`.
ENV HF_HOME=/hf-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false
RUN mkdir -p /hf-cache && chown supportlens:supportlens /hf-cache

COPY --chown=supportlens:supportlens alembic.ini ./
COPY --chown=supportlens:supportlens app ./app
COPY --chown=supportlens:supportlens data ./data
COPY --chown=supportlens:supportlens docker/entrypoint.sh /entrypoint.sh
RUN chmod 0755 /entrypoint.sh
USER supportlens

# Informational only: the server binds 0.0.0.0:${PORT:-8000} (Render injects PORT).
EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
CMD ["serve"]
