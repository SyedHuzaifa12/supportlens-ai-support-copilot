"""Golden query dataset: schema, loading and corpus-consistency validation.

The dataset is a JSONL file (``data/evaluation/golden_queries.jsonl``), one query per line. It was
authored from the seed documents *before* any model was run, so it was not tuned to the results.
Its limits are stated in every report: it is small, synthetic, and written by someone who knows
the corpus, so it is optimistic compared with real tickets.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.seed.documents import load_seed_documents
from app.seed.loader import DEFAULT_SEED_DIR

DEFAULT_DATASET = (
    Path(__file__).resolve().parents[2] / "data" / "evaluation" / "golden_queries.jsonl"
)


class ExpectedSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    section: str  # leaf heading, e.g. "Resolution"


class GoldenQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: str
    query: str = Field(min_length=3)
    tenant: str
    integration_key: str | None = None
    product_version: str | None = None
    expected_sources: list[str] = Field(default_factory=list)
    expected_sections: list[ExpectedSection] = Field(default_factory=list)
    must_not_retrieve: list[str] = Field(default_factory=list)
    note: str = ""

    @property
    def answerable(self) -> bool:
        return bool(self.expected_sources)

    @model_validator(mode="after")
    def _consistent(self) -> GoldenQuery:
        overlap = set(self.expected_sources) & set(self.must_not_retrieve)
        if overlap:
            raise ValueError(f"{self.id}: sources both expected and forbidden: {sorted(overlap)}")
        for sec in self.expected_sections:
            if sec.source not in self.expected_sources:
                raise ValueError(f"{self.id}: expected section of non-expected source {sec.source}")
        return self


class DatasetError(ValueError):
    pass


def load_dataset(path: Path = DEFAULT_DATASET) -> list[GoldenQuery]:
    queries: list[GoldenQuery] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            queries.append(GoldenQuery.model_validate(json.loads(line)))
        except (ValueError, json.JSONDecodeError) as exc:
            raise DatasetError(f"{path.name}:{number}: {exc}") from exc
    duplicates = [i for i, n in Counter(q.id for q in queries).items() if n > 1]
    if duplicates:
        raise DatasetError(f"duplicate query ids: {duplicates}")
    if not queries:
        raise DatasetError("dataset is empty")
    return queries


def dataset_sha256(path: Path = DEFAULT_DATASET) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_against_corpus(
    queries: list[GoldenQuery], documents_dir: Path | None = None
) -> list[str]:
    """Problems found when checking the dataset against the seed documents (empty = consistent)."""
    docs = load_seed_documents(documents_dir or DEFAULT_SEED_DIR / "documents")
    known_sources = {d.manifest.source_id for d in docs}
    known_tenants = {d.manifest.tenant for d in docs if d.manifest.tenant} | {
        "tenant_northstar",
        "tenant_orbit",
    }
    headings: dict[str, set[str]] = {}
    for d in docs:
        headings[d.manifest.source_id] = {
            line.lstrip("#").strip() for line in d.body.splitlines() if line.startswith("#")
        }
    problems: list[str] = []
    for q in queries:
        if q.tenant not in known_tenants:
            problems.append(f"{q.id}: unknown tenant {q.tenant}")
        for src in [*q.expected_sources, *q.must_not_retrieve]:
            if src not in known_sources:
                problems.append(f"{q.id}: unknown source {src}")
        for sec in q.expected_sections:
            if sec.section not in headings.get(sec.source, set()):
                problems.append(f"{q.id}: heading {sec.section!r} not found in {sec.source}")
    return problems
