#!/bin/sh
# API container entrypoint.
#
#   serve (default)  start the API on 0.0.0.0:${PORT:-8000}. Render injects PORT; locally it is 8000.
#   anything else    exec'd as given, e.g. `alembic upgrade head` or `python -m app.seed`.
#
# Migrations are NOT applied on every start by default: with several instances or workers that would
# race, and a deploy should run them once, deliberately (Render: pre-deploy command
# `alembic upgrade head`). The local docker-compose stack opts in with RUN_MIGRATIONS_ON_START=true.
set -eu

if [ "${RUN_MIGRATIONS_ON_START:-false}" = "true" ]; then
  echo "[entrypoint] applying database migrations (alembic upgrade head)"
  alembic upgrade head
fi

if [ "$#" -eq 0 ] || [ "$1" = "serve" ]; then
  # Single-container hosting (e.g. a free web tier with no worker type): also run the job worker in the
  # background. Opt-in; if the worker stops, the API keeps serving.
  if [ "${RUN_WORKER_IN_CONTAINER:-false}" = "true" ]; then
    echo "[entrypoint] starting the job worker in the background"
    python -m app.worker &
  fi
  exec uvicorn app.api.main:create_app --factory --host 0.0.0.0 --port "${PORT:-8000}"
fi

exec "$@"
