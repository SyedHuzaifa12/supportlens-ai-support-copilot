# Dependency locks

`pyproject.toml` declares *direct* dependencies. The `*.lock` files pin the full resolved,
hash-verified tree and are what the Docker images and CI install.

| File | Contents | Used by |
|---|---|---|
| `api.lock` | runtime deps of the API | `docker/Dockerfile.api` |
| `dev.lock` | runtime + test/lint deps | CI, `docker run ... pytest` |
| `ui.lock` | Streamlit + httpx only (from `ui.in`) | `docker/Dockerfile.ui` |
| `agents.lock` | Groq SDK + LangGraph (from `agents.in`), compiled **against `api.lock`** | `docker/Dockerfile.api` (after `api.lock`) |

Regenerate (compiled on the same Python as the images, 3.12):

```bash
docker run --rm -v "$PWD":/src -w /src python:3.12-slim sh -c '
  pip install -q pip-tools &&
  pip-compile -q --generate-hashes --strip-extras pyproject.toml -o requirements/api.lock &&
  pip-compile -q --generate-hashes --strip-extras --extra dev pyproject.toml -o requirements/dev.lock &&
  pip-compile -q --generate-hashes --strip-extras requirements/ui.in -o requirements/ui.lock'
```

## RAG dependencies and CPU-only PyTorch (Day 2)

`sentence-transformers`, `rank-bm25` and `numpy` are declared in `pyproject.toml` but are **not yet
in the hash-pinned locks**. `docker/Dockerfile.api` installs them in a separate step, with CPU-only
`torch` from the PyTorch CPU index (the default Linux wheel bundles several GB of unused CUDA
libraries). Follow-up: compile them into `api.lock`/`dev.lock` with a pinned `torch==X.Y.Z+cpu`
constraint. Models are never baked into the image; they live in the `hf_cache` volume and are
fetched once by `python -m app.rag.models prefetch`.

## Agent workflow dependencies (Day 3)

`groq` and `langgraph` are declared in `pyproject.toml` and hash-pinned in `agents.lock`, which is
compiled with `-c requirements/api.lock` so every package they share with the API keeps exactly the
version the API image already pins. Regenerate it (fast: no torch involved):

```bash
docker run --rm -v "$PWD":/src -w /src python:3.12-slim sh -c '
  pip install -q pip-tools &&
  pip-compile -q --generate-hashes --strip-extras -c requirements/api.lock     requirements/agents.in -o requirements/agents.lock'
```

For host development install it next to the dev lock: `pip install -r requirements/dev.lock -r requirements/agents.lock`.
Groq is the only LLM SDK; no other provider SDK is installed.
