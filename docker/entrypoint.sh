#!/bin/sh
# API container entrypoint: optionally apply migrations, then exec the server.
set -eu

if [ "${RUN_MIGRATIONS_ON_START:-true}" = "true" ]; then
  echo "[entrypoint] applying database migrations (alembic upgrade head)"
  alembic upgrade head
fi

exec "$@"
