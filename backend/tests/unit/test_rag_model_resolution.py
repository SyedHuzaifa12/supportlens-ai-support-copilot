"""Local HF-cache resolution: never networked, tolerant of intentionally skipped files."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.models import ModelSpec, ModelUnavailableError, resolve_local_snapshot

SHA = "a" * 40


def make_cache(
    root: Path,
    repo: str = "org/model",
    *,
    weights: str | None = "model.safetensors",
    config: bool = True,
    ref: str | None = "main",
) -> Path:
    base = root / f"models--{repo.replace('/', '--')}"
    snap = base / "snapshots" / SHA
    snap.mkdir(parents=True)
    if config:
        (snap / "config.json").write_text("{}")
    if weights:
        (snap / weights).write_bytes(b"x")
    if ref:
        (base / "refs").mkdir()
        (base / "refs" / ref).write_text(SHA)
    return snap


def spec(revision: str | None = None) -> ModelSpec:
    return ModelSpec("embedding", "org/model", revision)


def test_resolves_main_ref_to_snapshot_and_exposes_the_commit_sha(tmp_path: Path) -> None:
    snap = make_cache(tmp_path)
    assert resolve_local_snapshot(spec(), tmp_path) == snap
    assert resolve_local_snapshot(spec(), tmp_path).name == SHA


def test_pinned_commit_sha_resolves_without_a_ref_file(tmp_path: Path) -> None:
    make_cache(tmp_path, ref=None)
    assert resolve_local_snapshot(spec(SHA), tmp_path).name == SHA


def test_snapshot_without_onnx_or_bin_duplicates_is_accepted(tmp_path: Path) -> None:
    """Regression: huggingface_hub's own check rejected snapshots we deliberately trimmed."""
    make_cache(tmp_path, weights="model.safetensors")  # no onnx/, no pytorch_model.bin
    assert resolve_local_snapshot(spec(), tmp_path).is_dir()


def test_bin_only_checkpoint_is_accepted(tmp_path: Path) -> None:
    make_cache(tmp_path, weights="pytorch_model.bin")
    assert resolve_local_snapshot(spec(), tmp_path).is_dir()


@pytest.mark.parametrize("kwargs", [{"weights": None}, {"config": False}])
def test_incomplete_snapshots_are_rejected(tmp_path: Path, kwargs: dict) -> None:
    make_cache(tmp_path, **kwargs)
    with pytest.raises(ModelUnavailableError):
        resolve_local_snapshot(spec(), tmp_path)


def test_missing_model_error_names_the_prefetch_command(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError, match=r"python -m app\.rag\.models prefetch"):
        resolve_local_snapshot(spec(), tmp_path)


def test_a_different_pinned_revision_is_not_silently_substituted(tmp_path: Path) -> None:
    make_cache(tmp_path)
    with pytest.raises(ModelUnavailableError):
        resolve_local_snapshot(spec("b" * 40), tmp_path)
