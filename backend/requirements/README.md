# Dependency locks

`pyproject.toml` declares the *direct* dependencies: the core API runtime as `dependencies`, everything
else as optional extras. Each `*.lock` pins the full resolved tree **with hashes**, and the Docker image
installs them with `pip install --require-hashes`, so pip refuses any package whose hash is not in the
lock and nothing unpinned is installed at build time.

| Lock | Compiled from | Contents | Used by |
|---|---|---|---|
| `api.lock` | `pyproject.toml` | FastAPI, SQLAlchemy, Alembic, psycopg, pgvector, structlog... | image, dev |
| `agents.lock` | extra `agents`, `-c api.lock` | Groq SDK, Google GenAI SDK (optional Gemini fallback), LangGraph | image, dev |
| `rag.lock` | extra `rag`, `-c api.lock -c agents.lock`, `rag.constraints.txt`, `--allow-unsafe` | sentence-transformers, rank-bm25, numpy, **CPU-only PyTorch** (`torch==2.14.1+cpu`), `setuptools` (a torch dependency) | image, dev |
| `observability.lock` | extra `observability`, `-c api.lock`, `-c agents.lock` *without its `packaging` pin* | Langfuse 3.x SDK (optional; `--build-arg INSTALL_OBSERVABILITY=true`); pins `packaging==25.0` | optional image layer |
| `dev.lock` | extra `dev`, `-c api.lock` | `api.lock` + pytest, ruff, mypy, httpx2, type stubs | CI, developers |

Every lock is compiled with `-c` against the ones before it, so a package shared between sets has exactly
one version everywhere (the one deliberate exception is `packaging`, see the notes). `rag.lock` and
`dev.lock` hold only their own extra plus the base tree, so the layers are **additive**: `api.lock`, then
`agents.lock`, then `rag.lock` (this is exactly what the Dockerfile does). Install order for a full development environment:

```bash
pip install --require-hashes -r requirements/dev.lock
pip install --require-hashes -r requirements/agents.lock
pip install --require-hashes -r requirements/rag.lock     # also names the PyTorch CPU index
pip install -e . --no-deps
```

## Regenerate

Compiled on the same Python as the image (3.12), in Docker, from `backend/`, with the committed script:

```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "$PWD":/src python:3.12-slim sh /src/requirements/.compile_locks.sh
# one lock only: add  -e ONLY=rag | observability | dev
```

`.compile_locks.sh` compiles `rag`, `observability` and `dev`; `api.lock` and `agents.lock` are produced with
the same `pip-compile -q --generate-hashes --strip-extras` options (`api.lock` from `pyproject.toml`,
`agents.lock` from `--extra agents -c requirements/api.lock`). `pip-compile` keeps existing pins unless you
pass `--upgrade`.

The ~196 MB CPU PyTorch wheel can break mid-download on an unreliable connection, and `pip --retries`
restarts the whole download each time. If that happens, fetch it once with a resumable `curl -C -`, check its
SHA-256 against the `#sha256=` on the PyTorch CPU index page, put it in a directory and mount that directory
read-only at `/wheels` (`-v "$DIR":/wheels:ro`); the script then adds `--find-links /wheels` and strips that
line from the finished lock, which still records the **index** hashes.

## Notes and remaining supply-chain debt

- **Why CPU PyTorch is pinned separately.** The default Linux wheel bundles several GB of CUDA libraries this
  CPU-only service never uses. `torch==2.14.1+cpu` exists only on the PyTorch CPU index, so the `+cpu` local
  version cannot be satisfied from PyPI; the hashes in `rag.lock` still protect against a substituted wheel.
- **`setuptools` is pinned in `rag.lock`** (`--allow-unsafe`). torch declares `setuptools>=77.0.3`;
  pip-compile omits setuptools by default, and `--require-hashes` then refuses the unpinned requirement, so
  the image build failed until it was pinned.
- **`packaging` differs in `observability.lock`.** Every Langfuse 3.x release requires `packaging<26`, while
  the agents stack resolves to `packaging==26.3`. The tracer is written against the Langfuse v3 client, so
  the optional lock resolves its own `packaging` (25.0) instead of conflicting. Installing it on top of the
  other layers downgrades `packaging` for that build only; `pip check` reports a consistent environment
  (verified in a clean container). Langfuse 5.x allows `packaging<27` but is a different major version and
  has **not** been tried with the tracer.
- Models are never baked into the image or downloaded at build/request time: fetch them once with
  `python -m app.rag.models prefetch` into `HF_HOME` (compose: the `hf_cache` volume; Render: a disk).
  Model **weights** are pinned by Hugging Face revision (reported in diagnostics), not by these locks.
- The hash locks pin Python packages only. The base image (`python:3.12-slim`) is referenced by tag, not by
  digest, and the OS packages inside it are not locked. That is the remaining reproducibility gap.
- The archived Streamlit placeholder has its own lock in `frontend/legacy_streamlit/`.
