"""Deterministic lexical tokenizer used for BM25 (and nothing else).

Design goals, in order: determinism (same text -> same tokens, always), preserving support
vocabulary (error codes, versions, dates), and being simple enough to unit-test exhaustively.

Algorithm
---------
1. Unicode NFKC normalise, lower-case.
2. Extract "words": runs of ``[a-z0-9]`` optionally joined by ``_ . - /`` (so ``invalid_grant``,
   ``http_429``, ``iso-8601``, ``4.2`` and ``31/12/2026`` each survive as one compound word).
   A leading ``v`` before a digit is dropped first (``v4.2`` -> ``4.2``).
3. A compound word is emitted whole **and** as its parts, so a query for ``invalid grant`` still
   matches text containing ``invalid_grant`` and vice versa.
4. Drop English stopwords and single letters.
5. Light plural folding on purely alphabetic tokens (``retries -> retry``, ``tokens -> token``).
   This is deliberately *not* a full stemmer: it is a documented, predictable approximation.

Dense retrieval does not use this tokenizer; it sees the raw text.
"""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[a-z0-9]+(?:[._\-/][a-z0-9]+)*")
_SEPARATORS = re.compile(r"[._\-/]")
_VERSION_PREFIX = re.compile(r"^v(?=\d)")

STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have how i if in
    into is it its may might must no not of on or our so such than that the their them then
    there these they this those to was we were what when where which who why will with would
    you your
    """.split()  # noqa: SIM905 - a word list is clearer as text than as a list literal
)


def fold_plural(token: str) -> str:
    """Fold simple English plurals. Only touches alphabetic tokens longer than 3 characters."""
    if len(token) <= 3 or not token.isalpha():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Return BM25 tokens for ``text`` (duplicates preserved: term frequency matters)."""
    normalised = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for match in _WORD.finditer(normalised):
        word = _VERSION_PREFIX.sub("", match.group(0))  # v4.2 -> 4.2
        parts = _SEPARATORS.split(word)
        candidates = [word, *parts] if len(parts) > 1 else [word]
        for cand in candidates:
            if cand in STOPWORDS:
                continue
            if len(cand) < 2 and not cand.isdigit():
                continue
            tokens.append(fold_plural(cand))
    return tokens
