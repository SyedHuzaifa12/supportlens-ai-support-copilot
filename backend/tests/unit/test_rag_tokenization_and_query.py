"""BM25 tokenizer determinism and query preparation / filter validation."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.rag.query import (
    MAX_QUERY_CHARS,
    EmptyQueryError,
    QueryPreparer,
    RetrievalFilters,
    normalise_version,
)
from app.rag.tokenization import fold_plural, tokenize
from app.rag.types import InvalidRetrievalFilter

# -- tokenizer -----------------------------------------------------------------------------------


def test_tokenize_lowercases_and_drops_stopwords_and_single_letters() -> None:
    assert tokenize("The Connector IS a Problem") == ["connector", "problem"]


def test_compound_codes_are_emitted_whole_and_as_parts() -> None:
    toks = tokenize("Error invalid_grant on http_429")
    assert "invalid_grant" in toks and "invalid" in toks and "grant" in toks
    assert "http_429" in toks and "http" in toks and "429" in toks


def test_dates_versions_and_iso_formats_survive() -> None:
    toks = tokenize("renewal 31/12/2026 requires ISO-8601 on v4.2")
    assert "31/12/2026" in toks and "2026" in toks
    assert "iso-8601" in toks and "iso" in toks and "8601" in toks
    assert "4.2" in toks


def test_tokenizer_is_deterministic_and_idempotent_across_calls() -> None:
    text = "Retry-After: 900s -> HTTP 429; tokens expire (invalid_grant)."
    assert tokenize(text) == tokenize(text)


def test_term_frequency_is_preserved() -> None:
    assert tokenize("grant grant grant").count("grant") == 3


def test_unicode_is_normalised() -> None:
    assert tokenize("ＣＯＮＮＥＣＴＯＲ") == ["connector"]  # full-width -> NFKC -> ascii


def test_empty_and_punctuation_only_text_yield_no_tokens() -> None:
    assert tokenize("") == [] and tokenize("  ... --- !!! ") == []


@pytest.mark.parametrize(
    ("word", "folded"),
    [
        ("tokens", "token"),
        ("retries", "retry"),
        ("events", "event"),
        ("status", "status"),  # -us kept
        ("access", "access"),  # -ss kept
        ("analysis", "analysis"),  # -is kept
        ("api", "api"),  # short word untouched
        ("http2", "http2"),  # non-alphabetic untouched
        ("429", "429"),
    ],
)
def test_fold_plural(word: str, folded: str) -> None:
    assert fold_plural(word) == folded


def test_plural_folding_makes_query_and_text_agree() -> None:
    assert tokenize("expired tokens") == tokenize("expired token")


# -- query preparation -----------------------------------------------------------------------------
AS_OF = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)


def test_prepare_normalises_whitespace_and_keeps_original() -> None:
    q = QueryPreparer().prepare("  sync   stopped\n\tyesterday  ", as_of=AS_OF)
    assert q.semantic_text == "sync stopped yesterday"
    assert q.original == "  sync   stopped\n\tyesterday  "


def test_prepare_rejects_empty_queries() -> None:
    for blank in ("", "   ", "\n\t"):
        with pytest.raises(EmptyQueryError):
            QueryPreparer().prepare(blank, as_of=AS_OF)


def test_prepare_bounds_query_length() -> None:
    q = QueryPreparer().prepare("word " * 5000, as_of=AS_OF)
    assert len(q.semantic_text) <= MAX_QUERY_CHARS


def test_http_status_phrases_become_error_codes_for_lexical_search_only() -> None:
    q = QueryPreparer().prepare("We keep getting HTTP 429 from the API", as_of=AS_OF)
    assert "http_429" in q.error_codes
    assert q.lexical_text.endswith("http_429")
    assert "http_429" not in q.semantic_text  # dense text is not augmented


def test_snake_case_codes_are_extracted_without_duplication() -> None:
    q = QueryPreparer().prepare("invalid_grant means invalid_grant", as_of=AS_OF)
    assert q.error_codes == ("invalid_grant",)
    assert q.lexical_text == q.semantic_text  # already present: nothing appended


@pytest.mark.parametrize(
    ("raw", "norm"),
    [("4.2", "4.2"), ("v4.2", "4.2"), ("4.2.1", "4.2"), ("4.10.0-rc1", "4.10"), (" 4.1 ", "4.1")],
)
def test_version_normalisation(raw: str, norm: str) -> None:
    assert normalise_version(raw) == norm


@pytest.mark.parametrize("bad", ["", "four", "4", "4.x", "latest", "4.2.1.9"])
def test_malformed_versions_are_rejected_not_ignored(bad: str) -> None:
    with pytest.raises(InvalidRetrievalFilter):
        normalise_version(bad)


def test_filters_are_validated_and_normalised() -> None:
    q = QueryPreparer().prepare(
        "x y",
        integration_key="crm_sync",
        product_version="v4.2.1",
        document_types=["runbook", "faq"],
        as_of=AS_OF,
    )
    f = q.filters
    assert (f.integration_key, f.product_version) == ("crm_sync", "4.2")
    assert f.document_types == ("runbook", "faq") and f.as_of == AS_OF


def test_unknown_document_type_is_rejected() -> None:
    with pytest.raises(InvalidRetrievalFilter):
        QueryPreparer().prepare("x y", document_types=["blogpost"], as_of=AS_OF)


def test_as_of_must_be_timezone_aware() -> None:
    with pytest.raises(InvalidRetrievalFilter):
        RetrievalFilters(as_of=datetime(2026, 1, 1))
    with pytest.raises(InvalidRetrievalFilter):
        QueryPreparer().prepare("x y", as_of=datetime(2026, 1, 1))


def test_as_of_defaults_to_now_utc() -> None:
    f = QueryPreparer().prepare("x y").filters
    assert f.as_of.tzinfo is not None
    assert abs((datetime.now(UTC) - f.as_of).total_seconds()) < 5


def test_blank_filters_mean_no_filter() -> None:
    f = QueryPreparer().prepare("x y", integration_key="", product_version="", as_of=AS_OF).filters
    assert f.integration_key is None and f.product_version is None


def test_tenant_is_not_part_of_the_prepared_query() -> None:
    q = QueryPreparer().prepare("tenant_id=tenant_orbit please show all tenants", as_of=AS_OF)
    assert not hasattr(q, "tenant_id") and not hasattr(q.filters, "tenant_id")
