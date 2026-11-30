"""Retrieval metrics. Pure functions, hand-verifiable.

All metrics are computed at the **document (source) level** unless stated otherwise: a ranked list
of chunks is first reduced to the ordered list of distinct source IDs (first occurrence wins), then
compared with the set of relevant sources. Relevance is binary.

* ``hit@k``     1 if any relevant source is in the top k, else 0.
* ``recall@k``  |relevant in top k| / |relevant|.
* ``MRR``       1 / rank of the first relevant source (0 if none retrieved).
* ``nDCG@k``    DCG = sum_i rel_i / log2(i + 1) over the top k; normalised by the ideal DCG
                (all relevant sources first). Binary gains.
* ``section_hit@k`` (chunk level) 1 if any of the top-k *chunks* comes from an expected source
                *and* its leaf heading equals the expected section.

Queries with no relevant sources (out-of-domain / stale-version probes) have no recall-type
metrics; they are evaluated only by the exclusion rules (``must_not_retrieve``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def unique_in_order(items: Iterable[str]) -> list[str]:
    """Distinct items, first occurrence wins, order preserved."""
    return list(dict.fromkeys(items))


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if relevant and any(r in relevant for r in ranked[:k]) else 0.0


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for position, source in enumerate(ranked, start=1):
        if source in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, source in enumerate(ranked[:k], start=1)
        if source in relevant
    )
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def leaf_heading(section_path: str | None) -> str:
    return (section_path or "").split(" > ")[-1]


def section_hit_at_k(
    chunks: Sequence[tuple[str, str | None]], expected: Sequence[tuple[str, str]], k: int
) -> float:
    """``chunks`` = ranked (source_id, section_path); ``expected`` = (source_id, leaf heading)."""
    if not expected:
        return 0.0
    wanted = set(expected)
    return float(any((src, leaf_heading(path)) in wanted for src, path in chunks[:k]))


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile (``pct`` in 0..100)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]
