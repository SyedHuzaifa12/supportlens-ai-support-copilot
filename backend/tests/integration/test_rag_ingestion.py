"""Document ingestion against a real PostgreSQL+pgvector (fake embedder, no model download)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.rag.chunking import ChunkingConfig
from app.rag.ingestion import chunk_id_for, sanitise_error
from app.seed import ids
from app.seed.loader import seed_all
from tests.conftest import run_alembic
from tests.support.fakes import (
    BrokenEmbedder,
    FakeEmbedder,
    UnavailableEmbedder,
    WrongDimensionEmbedder,
)
from tests.support.rag_helpers import (
    DOCS_DIR,
    ingest_all,
    ingestion_service,
    seed_and_ingest,
    seed_copy,
    session_for,
    write_doc,
)


@pytest.fixture
def fresh_db(empty_db_factory: Callable[[], str]) -> str:
    """Migrated + seeded (rows registered, nothing chunked yet) throwaway database."""
    url = empty_db_factory()
    run_alembic(url, "upgrade", "head")
    engine = create_engine(url)
    try:
        with Session(engine) as s, s.begin():
            seed_all(s)
    finally:
        engine.dispose()
    return url


def scalar(url: str, sql: str, **params: object):  # type: ignore[no-untyped-def]
    engine = create_engine(url)
    try:
        with engine.connect() as c:
            return c.execute(text(sql), params).scalar_one()
    finally:
        engine.dispose()


def rows(url: str, sql: str, **params: object) -> list[tuple]:
    engine = create_engine(url)
    try:
        with engine.connect() as c:
            return [tuple(r) for r in c.execute(text(sql), params)]
    finally:
        engine.dispose()


def doc_state(url: str, source_id: str) -> tuple:
    return rows(
        url,
        "SELECT ingestion_status, chunk_count, ingestion_error, "
        "ingested_content_hash = content_hash FROM knowledge_documents WHERE source_id = :s",
        s=source_id,
    )[0]


# -- first ingestion ------------------------------------------------------------------------------
def test_all_seed_documents_ingest(fresh_db: str) -> None:
    report = ingest_all(fresh_db)
    assert report.counts() == {"created": 15}
    assert not report.failed
    summary = report.summary()
    assert summary["documents"] == 15 and summary["chunks_total"] >= 40
    assert summary["chunk_tokens"]["max"] <= 450
    assert scalar(fresh_db, "SELECT count(*) FROM document_chunks") == summary["chunks_total"]
    assert (
        scalar(
            fresh_db, "SELECT count(*) FROM knowledge_documents WHERE ingestion_status='ingested'"
        )
        == 15
    )


def test_embeddings_are_persisted_in_pgvector_at_exactly_384_dimensions(fresh_db: str) -> None:
    ingest_all(fresh_db)
    dims = rows(fresh_db, "SELECT DISTINCT vector_dims(embedding) FROM document_chunks")
    assert dims == [(384,)]
    assert scalar(fresh_db, "SELECT count(*) FROM document_chunks WHERE embedding IS NULL") == 0


def test_chunk_rows_carry_section_paths_and_provenance_metadata(fresh_db: str) -> None:
    ingest_all(fresh_db)
    path, meta = rows(
        fresh_db,
        "SELECT c.section_path, c.metadata FROM document_chunks c JOIN knowledge_documents d "
        "ON d.id = c.document_id WHERE d.source_id = 'KB-RUNBOOK-AUTH-001' AND c.section_path LIKE '%Resolution'",
    )[0]
    assert (
        path == "CRM Contact Sync - Authentication Failures and OAuth Reauthorisation > Resolution"
    )
    assert meta["source_id"] == "KB-RUNBOOK-AUTH-001"
    assert meta["chunker_version"] == "md-structure-v1"
    assert meta["embedding_id"] == "fake-hash-embedder@test-rev-1"
    assert meta["embedding_dimension"] == 384 and meta["char_end"] > meta["char_start"] >= 0
    assert len(meta["embedding_text_hash"]) == 64


def test_every_section_of_a_document_is_a_separate_chunk(fresh_db: str) -> None:
    ingest_all(fresh_db)
    sections = [
        r[0]
        for r in rows(
            fresh_db,
            "SELECT c.section_path FROM document_chunks c JOIN knowledge_documents d ON d.id=c.document_id "
            "WHERE d.source_id='KB-RUNBOOK-AUTH-001' ORDER BY c.chunk_index",
        )
    ]
    tails = [s.split(" > ", 1)[1] if " > " in s else "(root)" for s in sections]
    assert tails == ["Symptoms", "Cause", "Resolution", "Do not", "Escalation"]


def test_chunk_tenant_matches_document_tenant_for_private_and_global(fresh_db: str) -> None:
    ingest_all(fresh_db)
    mismatches = scalar(
        fresh_db,
        "SELECT count(*) FROM document_chunks c JOIN knowledge_documents d ON d.id = c.document_id "
        "WHERE c.tenant_id IS DISTINCT FROM d.tenant_id",
    )
    assert mismatches == 0
    orbit = ids.tenant_id("tenant_orbit")
    private = rows(
        fresh_db,
        "SELECT DISTINCT c.tenant_id FROM document_chunks c JOIN knowledge_documents d ON d.id=c.document_id "
        "WHERE d.source_id = 'ORBIT-PRIVATE-RUNBOOK-001'",
    )
    assert private == [(orbit,)]
    assert (
        scalar(
            fresh_db,
            "SELECT count(*) FROM document_chunks c JOIN knowledge_documents d ON d.id=c.document_id "
            "WHERE d.visibility='global' AND c.tenant_id IS NOT NULL",
        )
        == 0
    )


def test_chunk_ids_are_deterministic(fresh_db: str) -> None:
    ingest_all(fresh_db)
    r = rows(
        fresh_db,
        "SELECT c.id, c.document_id, c.chunk_index, c.content_hash FROM document_chunks c LIMIT 20",
    )
    for cid, doc_id, idx, h in r:
        assert cid == chunk_id_for(doc_id, idx, h)


def test_seeded_rows_start_pending_and_flip_to_ingested(fresh_db: str) -> None:
    assert (
        scalar(
            fresh_db, "SELECT count(*) FROM knowledge_documents WHERE ingestion_status='pending'"
        )
        == 15
    )
    ingest_all(fresh_db)
    status, count, error, fresh = doc_state(fresh_db, "KB-RUNBOOK-AUTH-001")
    assert status == "ingested" and count > 0 and error is None and fresh is True


# -- idempotency ----------------------------------------------------------------------------------
def snapshot(url: str) -> list[tuple]:
    return rows(
        url,
        "SELECT id, document_id, chunk_index, section_path, content, content_hash, embedding::text, metadata::text "
        "FROM document_chunks ORDER BY id",
    )


def test_reingesting_unchanged_documents_changes_nothing_and_does_no_embedding_work(
    fresh_db: str,
) -> None:
    embedder = FakeEmbedder()
    first = ingest_all(fresh_db, embedder)
    before, embedded_before = snapshot(fresh_db), embedder.document_texts_embedded
    assert embedded_before == first.summary()["chunks_total"]

    second = ingest_all(fresh_db, embedder)
    third = ingest_all(fresh_db, embedder)
    assert second.counts() == third.counts() == {"unchanged": 15}
    assert embedder.document_texts_embedded == embedded_before  # zero new embeddings
    assert snapshot(fresh_db) == before  # same rows, ids, vectors: no duplicates, no churn


def test_force_rebuilds_and_re_embeds_everything(fresh_db: str) -> None:
    embedder = FakeEmbedder()
    first = ingest_all(fresh_db, embedder)
    before = embedder.document_texts_embedded
    forced = ingest_all(fresh_db, embedder, force=True)
    assert forced.counts() == {"updated": 15}
    assert embedder.document_texts_embedded == before + first.summary()["chunks_total"]
    assert (
        scalar(fresh_db, "SELECT count(*) FROM document_chunks") == first.summary()["chunks_total"]
    )


def test_metadata_only_change_refreshes_metadata_without_touching_chunks(
    fresh_db: str, tmp_path: Path
) -> None:
    seed = seed_copy(tmp_path)
    embedder = FakeEmbedder()
    ingest_all(fresh_db, embedder, seed / "documents")
    before, n = snapshot(fresh_db), embedder.document_texts_embedded

    path = seed / "documents" / "KB-FAQ-SYNC-001.md"
    path.write_text(
        path.read_text(encoding="utf-8").replace("status: active", "status: superseded"),
        encoding="utf-8",
    )
    report = ingest_all(fresh_db, embedder, seed / "documents")
    assert report.counts() == {"unchanged": 15}
    assert embedder.document_texts_embedded == n and snapshot(fresh_db) == before
    assert (
        scalar(fresh_db, "SELECT status FROM knowledge_documents WHERE source_id='KB-FAQ-SYNC-001'")
        == "superseded"
    )


# -- content changes ------------------------------------------------------------------------------
def test_changed_document_is_rebuilt_reusing_embeddings_of_unchanged_chunks(
    fresh_db: str, tmp_path: Path
) -> None:
    seed = seed_copy(tmp_path)
    embedder = FakeEmbedder()
    first = ingest_all(fresh_db, embedder, seed / "documents")
    auth_chunks = scalar(
        fresh_db,
        "SELECT chunk_count FROM knowledge_documents WHERE source_id='KB-RUNBOOK-AUTH-001'",
    )
    before = embedder.document_texts_embedded

    path = seed / "documents" / "KB-RUNBOOK-AUTH-001.md"
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "Never ask the customer to send passwords, tokens or secrets in a ticket.",
            "Never ask the customer to send passwords, tokens or secrets in a ticket or chat.",
        ),
        encoding="utf-8",
    )
    # the seed registers the new hash (this is what a re-seed after a file edit does)
    engine = create_engine(fresh_db)
    try:
        with Session(engine) as s, s.begin():
            seed_all(s, seed)
    finally:
        engine.dispose()
    # ... and until re-ingestion the old chunks are stale: ingested hash != content hash
    assert doc_state(fresh_db, "KB-RUNBOOK-AUTH-001")[3] is False

    report = ingest_all(fresh_db, embedder, seed / "documents")
    assert report.counts() == {"updated": 1, "unchanged": 14}
    outcome = next(o for o in report.outcomes if o.status == "updated")
    assert outcome.source_id == "KB-RUNBOOK-AUTH-001"
    assert outcome.chunks == auth_chunks
    assert outcome.chunks_embedded == 1 and outcome.chunks_reused == auth_chunks - 1
    assert embedder.document_texts_embedded == before + 1  # only the edited section re-embedded
    assert doc_state(fresh_db, "KB-RUNBOOK-AUTH-001")[3] is True
    assert (
        scalar(
            fresh_db, "SELECT count(*) FROM document_chunks WHERE content LIKE '%ticket or chat%'"
        )
        == 1
    )
    assert (
        scalar(fresh_db, "SELECT count(*) FROM document_chunks") == first.summary()["chunks_total"]
    )


def test_old_chunk_text_is_gone_after_an_update(fresh_db: str, tmp_path: Path) -> None:
    seed = seed_copy(tmp_path)
    ingest_all(fresh_db, FakeEmbedder(), seed / "documents")
    path = seed / "documents" / "KB-FAQ-SYNC-001.md"
    path.write_text(
        path.read_text(encoding="utf-8").replace("every 15 minutes", "every 10 minutes"),
        encoding="utf-8",
    )
    ingest_all(fresh_db, FakeEmbedder(), seed / "documents")
    assert (
        scalar(
            fresh_db, "SELECT count(*) FROM document_chunks WHERE content LIKE '%every 15 minutes%'"
        )
        == 0
    )
    assert (
        scalar(
            fresh_db, "SELECT count(*) FROM document_chunks WHERE content LIKE '%every 10 minutes%'"
        )
        == 1
    )


def test_changing_the_embedding_model_identity_rebuilds_everything(fresh_db: str) -> None:
    old = FakeEmbedder(revision="rev-A")
    new = FakeEmbedder(revision="rev-B")
    ingest_all(fresh_db, old)
    report = ingest_all(fresh_db, new)
    assert report.counts() == {"updated": 15}
    assert (
        new.document_texts_embedded == report.summary()["chunks_total"]
    )  # nothing reused across models
    ids_ = {
        r[0]
        for r in rows(fresh_db, "SELECT DISTINCT metadata->>'embedding_id' FROM document_chunks")
    }
    assert ids_ == {"fake-hash-embedder@rev-B"}


def test_changing_chunk_settings_rebuilds_chunks(fresh_db: str) -> None:
    embedder = FakeEmbedder()
    engine = create_engine(fresh_db)
    try:
        ingestion_service(engine, embedder, ChunkingConfig(450, 80)).ingest_directory(DOCS_DIR)
        small = ingestion_service(engine, embedder, ChunkingConfig(60, 10)).ingest_directory(
            DOCS_DIR
        )
    finally:
        engine.dispose()
    assert small.counts() == {"updated": 15}
    assert scalar(fresh_db, "SELECT max(token_count) FROM document_chunks") <= 60


# -- duplicates -----------------------------------------------------------------------------------
def test_identical_content_under_another_source_id_is_skipped_as_duplicate(
    fresh_db: str, tmp_path: Path
) -> None:
    seed = seed_copy(tmp_path)
    src = (seed / "documents" / "KB-FAQ-SYNC-001.md").read_text(encoding="utf-8")
    (seed / "documents" / "KB-FAQ-SYNC-002.md").write_text(
        src.replace("source_id: KB-FAQ-SYNC-001", "source_id: KB-FAQ-SYNC-002"), encoding="utf-8"
    )
    engine = create_engine(fresh_db)
    try:
        with Session(engine) as s, s.begin():
            seed_all(s, seed)
    finally:
        engine.dispose()
    report = ingest_all(fresh_db, FakeEmbedder(), seed / "documents")
    dup = next(o for o in report.outcomes if o.source_id == "KB-FAQ-SYNC-002")
    assert dup.status == "skipped_duplicate" and dup.duplicate_of == "KB-FAQ-SYNC-001"
    assert doc_state(fresh_db, "KB-FAQ-SYNC-002")[:2] == ("skipped_duplicate", 0)
    assert (
        scalar(
            fresh_db,
            "SELECT count(*) FROM document_chunks c JOIN knowledge_documents d ON d.id=c.document_id "
            "WHERE d.source_id='KB-FAQ-SYNC-002'",
        )
        == 0
    )


def test_same_content_in_different_tenant_scopes_is_not_a_duplicate(
    fresh_db: str, tmp_path: Path
) -> None:
    d = tmp_path / "docs"
    d.mkdir()
    body = "# Shared\n\nThe very same text.\n"
    write_doc(d, "SCOPE-A", body, visibility="tenant", tenant="tenant_northstar")
    write_doc(d, "SCOPE-B", body, visibility="tenant", tenant="tenant_orbit")
    write_doc(d, "SCOPE-C", body)  # global
    report = ingest_all(fresh_db, FakeEmbedder(), d)
    assert report.counts() == {"created": 3}


# -- failure handling -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "embedder_cls", [WrongDimensionEmbedder, BrokenEmbedder, UnavailableEmbedder]
)
def test_embedding_failures_leave_no_partial_state_and_are_tracked(
    fresh_db: str, embedder_cls: type
) -> None:
    report = ingest_all(fresh_db, embedder_cls())
    assert report.counts() == {"failed": 15}
    assert scalar(fresh_db, "SELECT count(*) FROM document_chunks") == 0
    status, count, error, _ = doc_state(fresh_db, "KB-RUNBOOK-AUTH-001")
    assert status == "failed" and count == 0 and error
    assert len(error) <= 300 and "\n" not in error
    # failed documents are not retrievable: eligibility requires status 'ingested'
    assert (
        scalar(
            fresh_db, "SELECT count(*) FROM knowledge_documents WHERE ingestion_status = 'ingested'"
        )
        == 0
    )


def test_dimension_mismatch_is_reported_with_both_numbers(fresh_db: str) -> None:
    report = ingest_all(fresh_db, WrongDimensionEmbedder())
    assert "383" in (report.failed[0].error or "") and "384" in (report.failed[0].error or "")


def test_a_failed_reingestion_keeps_the_previous_good_state_and_records_the_error(
    fresh_db: str, tmp_path: Path
) -> None:
    seed = seed_copy(tmp_path)
    ingest_all(fresh_db, FakeEmbedder(), seed / "documents")
    good = snapshot(fresh_db)

    path = seed / "documents" / "KB-FAQ-SYNC-001.md"
    path.write_text(
        path.read_text(encoding="utf-8") + "\n## New section\n\nExtra text.\n", encoding="utf-8"
    )
    report = ingest_all(fresh_db, BrokenEmbedder(), seed / "documents")
    assert [o.source_id for o in report.failed] == ["KB-FAQ-SYNC-001"]
    assert snapshot(fresh_db) == good  # transaction rolled back: nothing half-written
    status, count, error, fresh = doc_state(fresh_db, "KB-FAQ-SYNC-001")
    assert status == "ingested" and count > 0 and fresh is True  # old content still served
    assert error and "EmbeddingError" in error

    # the next successful run clears the error
    ok = ingest_all(fresh_db, FakeEmbedder(), seed / "documents")
    assert ok.counts()["updated"] == 1
    assert doc_state(fresh_db, "KB-FAQ-SYNC-001")[2] is None


def test_one_bad_document_does_not_stop_the_others(fresh_db: str, tmp_path: Path) -> None:
    d = tmp_path / "docs"
    d.mkdir()
    write_doc(d, "GOOD-1", "# Good\n\nSome useful text here.\n")
    (d / "BROKEN-1.md").write_text("no front matter at all\n", encoding="utf-8")
    (d / "BROKEN-2.md").write_text(
        "---\nsource_id: B2\n---\nmissing required fields\n", encoding="utf-8"
    )
    write_doc(d, "GOOD-2", "# Good Two\n\nMore useful text.\n")
    report = ingest_all(fresh_db, FakeEmbedder(), d)
    assert report.counts() == {"created": 2, "failed": 2}
    assert {o.source_id for o in report.failed} == {"BROKEN-1", "BROKEN-2"}
    assert scalar(fresh_db, "SELECT count(*) FROM document_chunks") >= 2


def test_document_for_an_unknown_tenant_fails_atomically(fresh_db: str, tmp_path: Path) -> None:
    d = tmp_path / "docs"
    d.mkdir()
    write_doc(d, "GHOST-1", "# Ghost\n\nSecret text.\n", visibility="tenant", tenant="tenant_ghost")
    report = ingest_all(fresh_db, FakeEmbedder(), d)
    assert report.counts() == {"failed": 1}
    assert scalar(fresh_db, "SELECT count(*) FROM document_chunks") == 0
    assert (
        scalar(fresh_db, "SELECT count(*) FROM knowledge_documents WHERE source_id='GHOST-1'") == 0
    )


def test_failure_message_never_contains_document_text(fresh_db: str, tmp_path: Path) -> None:
    d = tmp_path / "docs"
    d.mkdir()
    write_doc(d, "SECRET-DOC", "# S\n\nTOP-SECRET-PAYLOAD-12345 should never be logged.\n")
    report = ingest_all(fresh_db, WrongDimensionEmbedder(), d)
    assert "TOP-SECRET-PAYLOAD" not in (report.failed[0].error or "")
    stored = scalar(
        fresh_db, "SELECT ingestion_error FROM knowledge_documents WHERE source_id='SECRET-DOC'"
    )
    assert "TOP-SECRET-PAYLOAD" not in stored


def test_sanitise_error_strips_sql_and_parameters() -> None:
    from sqlalchemy.exc import DBAPIError

    class Driver(Exception):
        pass

    exc = DBAPIError(
        "INSERT INTO t VALUES (%(p)s)", {"p": "SECRET-CONTENT"}, Driver("boom\nsecond line SECRET")
    )
    out = sanitise_error(exc)
    assert out == "Driver: boom"
    assert "SECRET" not in out and "INSERT" not in out
    assert len(sanitise_error(ValueError("x" * 1000))) <= 300


# -- formats --------------------------------------------------------------------------------------
def test_plain_text_documents_are_supported(fresh_db: str, tmp_path: Path) -> None:
    d = tmp_path / "docs"
    d.mkdir()
    write_doc(
        d, "TXT-1", "Just a plain text note about reauthorising the connector.", suffix=".txt"
    )
    report = ingest_all(fresh_db, FakeEmbedder(), d)
    assert report.counts() == {"created": 1}
    assert (
        scalar(fresh_db, "SELECT section_path FROM document_chunks") == "TXT-1"
    )  # root path = title


def test_long_sections_are_split_into_multiple_chunks_with_overlap(
    fresh_db: str, tmp_path: Path
) -> None:
    d = tmp_path / "docs"
    d.mkdir()
    para = lambda i: f"Paragraph {i} " + "filler " * 40  # noqa: E731  (~42 words)
    write_doc(d, "LONG-1", "# Long\n\n## Big\n\n" + "\n\n".join(para(i) for i in range(12)))
    engine = create_engine(fresh_db)
    try:
        report = ingestion_service(
            engine, FakeEmbedder(), ChunkingConfig(100, 50)
        ).ingest_directory(d)
    finally:
        engine.dispose()
    assert report.counts() == {"created": 1}
    got = rows(
        fresh_db,
        "SELECT chunk_index, (metadata->>'char_start')::int, (metadata->>'char_end')::int, token_count, section_path FROM document_chunks ORDER BY chunk_index",
    )
    assert len(got) > 4 and {g[4] for g in got} == {"Long > Big"}
    assert all(g[3] <= 100 for g in got)
    assert all(
        b[1] < a[2] for a, b in zip(got, got[1:], strict=False)
    )  # overlap persisted in spans


def test_seed_and_ingest_helper_is_consistent(fresh_db: str) -> None:
    assert seed_and_ingest(fresh_db).counts() == {"created": 15}
    with session_for(fresh_db) as s:
        assert (
            s.execute(text("SELECT count(DISTINCT document_id) FROM document_chunks")).scalar_one()
            == 15
        )
