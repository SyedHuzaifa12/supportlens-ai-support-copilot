"""RRF scoring/ordering and genuine BM25 scoring (no database)."""

from __future__ import annotations

import math
import uuid

import pytest

from app.rag.bm25_retriever import LuceneIdfBM25, build_index
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.tokenization import tokenize
from tests.support.builders import cand, make_record

# -- RRF -----------------------------------------------------------------------------------------


def test_rrf_formula_with_two_retrievers() -> None:
    dense = [cand(1, 1, 0.9), cand(2, 2, 0.8), cand(3, 3, 0.7)]
    bm25 = [cand(3, 1, 12.0), cand(1, 2, 5.0), cand(4, 3, 1.0)]
    fused = {f.record.chunk_id.int: f for f in reciprocal_rank_fusion(dense, bm25, k=60)}
    assert fused[1].rrf_score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3].rrf_score == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2].rrf_score == pytest.approx(1 / 62)  # dense only
    assert fused[4].rrf_score == pytest.approx(1 / 63)  # bm25 only


def test_rrf_sample_ranking_and_provenance_is_preserved() -> None:
    dense = [cand(1, 1, 0.9), cand(2, 2, 0.8), cand(3, 3, 0.7)]
    bm25 = [cand(3, 1, 12.0), cand(1, 2, 5.0), cand(4, 3, 1.0)]
    out = reciprocal_rank_fusion(dense, bm25, k=60)
    # chunk 1: 1/61+1/62=0.03252 ; chunk 3: 1/63+1/61=0.03226 ; chunk 2: 1/62 ; chunk 4: 1/63
    assert [f.record.chunk_id.int for f in out] == [1, 3, 2, 4]
    assert [f.fused_rank for f in out] == [1, 2, 3, 4]
    one = out[0]
    assert (one.dense_rank, one.dense_score, one.bm25_rank, one.bm25_score) == (1, 0.9, 2, 5.0)
    two = out[2]
    assert (two.dense_rank, two.bm25_rank, two.bm25_score) == (2, None, None)
    four = out[3]
    assert (four.dense_rank, four.dense_score, four.bm25_rank) == (None, None, 3)


def test_rrf_deduplicates_by_chunk_id() -> None:
    dense = [cand(1, 1), cand(2, 2)]
    bm25 = [cand(2, 1), cand(1, 2)]
    out = reciprocal_rank_fusion(dense, bm25)
    assert len(out) == 2 and {f.record.chunk_id.int for f in out} == {1, 2}


def test_rrf_repeated_chunk_in_one_list_counts_once_at_its_best_rank() -> None:
    dense = [cand(1, 1), cand(2, 2), cand(1, 3)]
    out = {f.record.chunk_id.int: f for f in reciprocal_rank_fusion(dense, [], k=60)}
    assert out[1].rrf_score == pytest.approx(1 / 61) and out[1].dense_rank == 1


def test_rrf_single_retriever_cases() -> None:
    only_dense = reciprocal_rank_fusion([cand(1, 1), cand(2, 2)], [])
    assert [f.record.chunk_id.int for f in only_dense] == [1, 2]
    assert all(f.bm25_rank is None for f in only_dense)
    only_bm25 = reciprocal_rank_fusion([], [cand(7, 1), cand(8, 2)])
    assert [f.record.chunk_id.int for f in only_bm25] == [7, 8]
    assert all(f.dense_rank is None for f in only_bm25)
    assert reciprocal_rank_fusion([], []) == []


def test_rrf_ties_break_deterministically() -> None:
    # chunk 1 is dense-rank-1 only, chunk 2 is bm25-rank-1 only: identical scores
    out = reciprocal_rank_fusion([cand(1, 1)], [cand(2, 1)])
    assert out[0].rrf_score == out[1].rrf_score
    assert [f.record.chunk_id.int for f in out] == [1, 2]  # dense wins an exact tie
    # and the result is independent of input list identity/order of construction
    again = reciprocal_rank_fusion([cand(1, 1)], [cand(2, 1)])
    assert [f.record.chunk_id for f in out] == [f.record.chunk_id for f in again]


def test_rrf_tie_break_prefers_better_best_rank_then_chunk_id() -> None:
    # 1: dense rank 2 only ; 2: bm25 rank 2 only ; 3: dense rank 1 only -> scores: 3 > {1,2}
    out = reciprocal_rank_fusion([cand(3, 1), cand(1, 2)], [cand(9, 1), cand(2, 2)])
    ids = [f.record.chunk_id.int for f in out]
    assert ids[:2] == [3, 9]  # both rank-1 singles first (dense before bm25)
    assert ids[2:] == [1, 2]


def test_rrf_uses_list_position_not_the_rank_field() -> None:
    mislabeled = [cand(1, rank=99), cand(2, rank=1)]
    out = {f.record.chunk_id.int: f for f in reciprocal_rank_fusion(mislabeled, [], k=60)}
    assert out[1].dense_rank == 1 and out[2].dense_rank == 2


def test_rrf_k_changes_scores_but_not_validity() -> None:
    a = reciprocal_rank_fusion([cand(1, 1)], [], k=1)[0].rrf_score
    b = reciprocal_rank_fusion([cand(1, 1)], [], k=60)[0].rrf_score
    assert a == pytest.approx(1 / 2) and b == pytest.approx(1 / 61)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], k=0)


def test_rrf_rewards_agreement_between_retrievers() -> None:
    # a chunk ranked 3rd by both beats chunks ranked 1st/2nd by only one retriever
    dense = [cand(1, 1), cand(2, 2), cand(5, 3)]
    bm25 = [cand(3, 1), cand(4, 2), cand(5, 3)]
    out = reciprocal_rank_fusion(dense, bm25, k=60)
    assert out[0].record.chunk_id.int == 5


# -- BM25 ------------------------------------------------------------------------------------------


def _docs(*texts: str):  # type: ignore[no-untyped-def]
    return [
        make_record(i + 1, content=t, document_title="", section_path=None)
        for i, t in enumerate(texts)
    ]


def test_idf_is_non_negative_even_for_ubiquitous_terms() -> None:
    corpus = [["common", "alpha"], ["common", "beta"], ["common", "gamma"]]
    bm = LuceneIdfBM25(corpus)
    assert all(v > 0 for v in bm.idf.values())
    # rank_bm25's stock IDF would be negative here (term in every document)
    from rank_bm25 import BM25Okapi

    assert min(BM25Okapi(corpus).idf.values()) <= 0


def test_idf_matches_the_documented_formula() -> None:
    bm = LuceneIdfBM25([["a", "b"], ["a", "c"], ["d"]])
    n, df = 3, 2
    assert bm.idf["a"] == pytest.approx(math.log(1 + (n - df + 0.5) / (df + 0.5)))
    assert bm.idf["d"] == pytest.approx(math.log(1 + (n - 1 + 0.5) / (1 + 0.5)))


def test_bm25_score_matches_hand_computation() -> None:
    """Okapi BM25, k1=1.5, b=0.75, on a 2-document corpus (one query term)."""
    corpus = [["grant", "token", "token"], ["slack", "channel"]]
    bm = LuceneIdfBM25(corpus)
    k1, b = 1.5, 0.75
    avgdl = (3 + 2) / 2
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    tf, dl = 2, 3
    expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    assert bm.get_scores(["token"])[0] == pytest.approx(expected)
    assert bm.get_scores(["token"])[1] == 0.0


def test_bm25_ranks_the_matching_document_first() -> None:
    idx = build_index(
        _docs(
            "slack channel archived invite the bot",
            "invalid_grant means the refresh token was revoked reauthorise the connector",
            "rate limit http 429 retry after cooldown",
        )
    )
    hits = idx.search(tokenize("invalid_grant refresh token"), top_k=5)
    assert hits[0].record.chunk_id.int == 2 and hits[0].rank == 1
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(h.score > 0 for h in hits)


def test_bm25_only_returns_chunks_that_match_a_query_term() -> None:
    idx = build_index(_docs("alpha beta", "gamma delta", "epsilon zeta"))
    hits = idx.search(tokenize("alpha"), top_k=10)
    assert [h.record.chunk_id.int for h in hits] == [1]


def test_bm25_respects_top_k_and_is_deterministic() -> None:
    idx = build_index(_docs(*[f"token word{i}" for i in range(10)]))
    q = tokenize("token")
    first = idx.search(q, top_k=4)
    assert len(first) == 4
    assert [h.record.chunk_id for h in first] == [h.record.chunk_id for h in idx.search(q, 4)]
    # all scores tie here -> ties break by chunk id
    ids = [str(h.record.chunk_id) for h in first]
    assert ids == sorted(ids)


def test_bm25_empty_inputs_are_safe() -> None:
    idx = build_index(_docs("alpha beta"))
    assert idx.search([], 5) == []
    assert idx.search(tokenize("unseen"), 5) == []
    assert idx.search(tokenize("the a of"), 5) == []  # query of only stopwords


def test_single_chunk_corpus_still_scores() -> None:
    idx = build_index(_docs("invalid_grant means reauthorise"))
    assert len(idx.search(tokenize("invalid_grant"), 5)) == 1


def test_bm25_indexes_contextual_text_so_headings_are_searchable() -> None:
    recs = [
        make_record(
            1,
            content="step one do this",
            document_title="Auth Runbook",
            section_path="Auth Runbook > Resolution",
        ),
        make_record(
            2, content="step one do this", document_title="Other", section_path="Other > Misc"
        ),
    ]
    hits = build_index(recs).search(tokenize("resolution"), 5)
    assert [h.record.chunk_id.int for h in hits] == [1]


def test_token_cache_is_used_and_keyed_by_content() -> None:
    cache: dict[str, list[str]] = {}
    recs = _docs("alpha beta", "gamma")
    build_index(recs, cache)
    assert len(cache) == 2
    build_index(recs, cache)
    assert len(cache) == 2  # no growth on rebuild
    changed = [
        make_record(
            1,
            content="alpha beta CHANGED",
            content_hash="f" * 64,
            document_title="",
            section_path=None,
        )
    ]
    build_index(changed, cache)
    assert len(cache) == 3  # new content -> new key, never a stale hit


def test_chunk_ids_are_uuids_in_results() -> None:
    hits = build_index(_docs("alpha")).search(["alpha"], 1)
    assert isinstance(hits[0].record.chunk_id, uuid.UUID)
