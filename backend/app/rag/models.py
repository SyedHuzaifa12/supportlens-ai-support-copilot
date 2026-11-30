"""Model registry, local-cache resolution and the model prefetch/verify CLI.

Policy (docs: Day 2 prompt section 3)
-------------------------------------
* Request-time code (**and** the Docker image build) never downloads anything. Adapters resolve
  models with ``local_files_only=True`` and raise :class:`ModelUnavailableError` with the exact
  command to run when a model is missing.
* The only code that touches the network is :func:`prefetch`, run explicitly::

      python -m app.rag.models prefetch      # download once into the persistent HF cache
      python -m app.rag.models verify        # load both models, check dimension + ordering
      python -m app.rag.models status        # what is cached, at which commit SHA

* Everything uses one cache root: ``Settings.hf_home`` (= ``HF_HOME``) + ``/hub``, passed
  explicitly to every Hugging Face call, so the prefetch command, the adapters and the Docker
  volume mount cannot disagree.
* The resolved Hugging Face commit SHA (the snapshot directory name) is reported everywhere as the
  model *revision*. Pin it with ``EMBEDDING_REVISION`` / ``RERANKER_REVISION``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.rag.types import RagError

log = get_logger(__name__)

# Weights we do not need for CPU PyTorch inference; skipping them roughly halves the download.
_IGNORE = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot", "*.tflite", "*.mlmodel"]


class ModelUnavailableError(RagError):
    """A required model is not in the local cache or failed to initialise."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    role: str  # "embedding" | "reranker"
    repo_id: str
    revision: str | None  # pinned commit SHA, or None for "main"

    @staticmethod
    def embedding(settings: Settings) -> ModelSpec:
        return ModelSpec("embedding", settings.embedding_model, settings.embedding_revision or None)

    @staticmethod
    def reranker(settings: Settings) -> ModelSpec:
        return ModelSpec("reranker", settings.reranker_model, settings.reranker_revision or None)


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    """What was actually loaded. ``revision`` is the resolved commit SHA."""

    model: str
    revision: str
    dimension: int | None = None

    @property
    def id(self) -> str:
        return f"{self.model}@{self.revision}"


def hf_cache_dir(settings: Settings) -> Path | None:
    """``<HF_HOME>/hub`` when configured, else ``None`` (the Hugging Face default)."""
    return Path(settings.hf_home) / "hub" if settings.hf_home else None


def _default_cache_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def resolve_local_snapshot(spec: ModelSpec, cache_dir: Path | None) -> Path:
    """Locate ``spec`` in the local cache. Never touches the network.

    Reads the Hugging Face cache layout directly (``models--org--name/{refs,snapshots}``) instead
    of calling ``snapshot_download(local_files_only=True)``: recent ``huggingface_hub`` versions
    reject a snapshot as "incomplete" when files we deliberately skip (ONNX, duplicate ``.bin``
    weights) are absent. What we require is a config file and model weights.
    """
    root = (cache_dir or _default_cache_dir()) / f"models--{spec.repo_id.replace('/', '--')}"
    hint = (
        f"{spec.role} model {spec.repo_id!r}{'@' + spec.revision if spec.revision else ''} is not "
        f"in the local cache ({cache_dir or 'default HF cache'}). "
        "Run: python -m app.rag.models prefetch"
    )
    revision = spec.revision or "main"
    ref_file = root / "refs" / revision
    commit = ref_file.read_text(encoding="utf-8").strip() if ref_file.is_file() else revision
    snapshot = root / "snapshots" / commit
    complete = (
        snapshot.is_dir()
        and (snapshot / "config.json").exists()
        and (any(snapshot.glob("*.safetensors")) or any(snapshot.glob("*.bin")))
    )
    if not complete:
        raise ModelUnavailableError(hint)
    return snapshot


def prefetch(spec: ModelSpec, cache_dir: Path | None) -> Path:
    """Download ``spec`` into the cache (the only network-using function in this package)."""
    from huggingface_hub import snapshot_download

    def fetch(extra_ignore: list[str]) -> Path:
        return Path(
            snapshot_download(
                repo_id=spec.repo_id,
                revision=spec.revision,
                cache_dir=str(cache_dir) if cache_dir else None,
                ignore_patterns=[*_IGNORE, *extra_ignore],
            )
        )

    path = fetch(["*.bin"])  # prefer safetensors
    if not any(path.glob("*.safetensors")):
        path = fetch([])  # repo ships only a .bin checkpoint
    if not (any(path.glob("*.safetensors")) or any(path.glob("*.bin"))):
        raise ModelUnavailableError(f"no model weights found for {spec.repo_id}")
    return path


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------
def _status(settings: Settings) -> dict[str, Any]:
    out: dict[str, Any] = {"hf_cache": str(hf_cache_dir(settings) or "default")}
    for spec in (ModelSpec.embedding(settings), ModelSpec.reranker(settings)):
        try:
            path = resolve_local_snapshot(spec, hf_cache_dir(settings))
            out[spec.role] = {"model": spec.repo_id, "cached": True, "revision": path.name}
        except ModelUnavailableError:
            out[spec.role] = {"model": spec.repo_id, "cached": False, "revision": None}
    return out


def _verify(settings: Settings) -> dict[str, Any]:
    """Load both real models and check what the pipeline relies on. Raises on any failure."""
    from app.rag.embeddings import SentenceTransformerEmbedder
    from app.rag.reranker import CrossEncoderReranker

    report: dict[str, Any] = {}

    t0 = time.perf_counter()
    embedder = SentenceTransformerEmbedder(settings)
    vectors = embedder.embed_documents(
        ["The connector status is auth_expired.", "HTTP 429 means too many requests."]
    )
    query_vec = embedder.embed_query("why did the oauth token stop working")
    assert len(vectors) == 2 and all(len(v) == settings.embedding_dimensions for v in vectors)
    assert len(query_vec) == settings.embedding_dimensions
    norm = sum(x * x for x in query_vec) ** 0.5
    report["embedding"] = {
        "model": embedder.identity.model,
        "revision": embedder.identity.revision,
        "dimension": len(query_vec),
        "query_vector_l2_norm": round(norm, 4),
        "token_count_sample": embedder.count_tokens("invalid_grant means the refresh token died"),
        "load_and_encode_seconds": round(time.perf_counter() - t0, 2),
    }

    t0 = time.perf_counter()
    reranker = CrossEncoderReranker(settings)
    query = "connector shows invalid_grant, how do I reauthorise it"
    passages = [
        "Slack channel archived; invite the bot again.",  # irrelevant
        "Reauthorise the connector with a fresh OAuth consent after invalid_grant.",  # relevant
    ]
    scores = reranker.score(query, passages)
    if not scores[1] > scores[0]:
        raise ModelUnavailableError(f"cross-encoder ordering sanity check failed: {scores}")
    report["reranker"] = {
        "model": reranker.identity.model,
        "revision": reranker.identity.revision,
        "scores_irrelevant_vs_relevant": [round(s, 4) for s in scores],
        "load_and_score_seconds": round(time.perf_counter() - t0, 2),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.rag.models", description=__doc__)
    parser.add_argument("command", choices=["prefetch", "verify", "status"])
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    try:
        if args.command == "status":
            result = _status(settings)
        elif args.command == "prefetch":
            result = {}
            for spec in (ModelSpec.embedding(settings), ModelSpec.reranker(settings)):
                started = time.perf_counter()
                path = prefetch(spec, hf_cache_dir(settings))
                result[spec.role] = {
                    "model": spec.repo_id,
                    "revision": path.name,
                    "seconds": round(time.perf_counter() - started, 1),
                }
            result["hf_cache"] = str(hf_cache_dir(settings) or "default")
        else:
            result = _verify(settings)
    except (ModelUnavailableError, AssertionError, RagError) as exc:
        log.error("model_command_failed", command=args.command, error=str(exc)[:500])
        print(json.dumps({"status": "failed", "error": str(exc)[:500]}, indent=2))
        return 1
    print(json.dumps({"status": "ok", **result}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
