# ARCHIVED (Day 4): the Day 1 Streamlit placeholder. Not part of docker-compose, any deployment or any
# build. Build context is this directory:  docker build -t supportlens-legacy-ui frontend/legacy_streamlit
# syntax=docker/dockerfile:1
# The UI container intentionally carries only Streamlit + httpx: no DB driver, no provider
# SDKs, no application services. It can only reach the system through the HTTP API.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /ui

COPY requirements.lock requirements.lock
RUN pip install --require-hashes -r requirements.lock

RUN useradd --create-home --uid 10001 supportlens
COPY --chown=supportlens:supportlens app.py ./
USER supportlens

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
