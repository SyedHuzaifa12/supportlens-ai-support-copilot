"""Structure-aware Markdown/text chunking.

Algorithm (``CHUNKER_VERSION`` is stored with every chunk so a change forces re-chunking)
------------------------------------------------------------------------------------------
1. **Sections first.** ATX headings (``#``..``######``, ignoring ``#`` inside fenced code) split
   the document into sections; each section carries its heading path, e.g.
   ``"Title > Resolution"``. Text before the first heading belongs to the document title.
   A chunk **never spans two sections**, so unrelated content is never merged.
2. **Blocks.** Inside a section, text is split on blank lines. Fenced code blocks and tables are
   kept intact (blank lines inside a fence do not split it).
3. **Packing.** Consecutive blocks are packed greedily up to ``size_tokens``.
4. **Oversize blocks** are split recursively: lines -> sentences -> word windows. Word windows
   carry their own word-level overlap.
5. **Overlap.** When a section needs several chunks, the next chunk starts with the trailing whole
   units of the previous chunk, up to ``overlap_tokens``. Overlap never crosses a section.

Every chunk is an exact slice of the normalised body, so ``char_start``/``char_end`` are precise
and let the context builder detect overlapping evidence exactly.

Token counting is injected. In production it is the embedding model's own tokenizer (so chunk
sizes are measured in the units the model truncates at); tests inject a whitespace counter.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

CHUNKER_VERSION = "md-structure-v1"

TokenCounter = Callable[[str], int]

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")
_WORD = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    size_tokens: int = 450
    overlap_tokens: int = 80

    def __post_init__(self) -> None:
        if self.size_tokens < 1:
            raise ValueError("size_tokens must be positive")
        if not 0 <= self.overlap_tokens < self.size_tokens:
            raise ValueError("overlap_tokens must be >= 0 and smaller than size_tokens")


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    index: int
    text: str
    section_path: str
    heading_level: int
    token_count: int
    char_start: int
    char_end: int


@dataclass(frozen=True, slots=True)
class _Section:
    path: str
    level: int
    start: int  # offset in body where the section content begins
    end: int


@dataclass(frozen=True, slots=True)
class _Unit:
    start: int
    end: int
    pre_overlapped: bool = False  # produced by word-window splitting (already overlaps)


class MarkdownChunker:
    def __init__(self, config: ChunkingConfig, count_tokens: TokenCounter) -> None:
        self.config = config
        self._count = count_tokens

    # ------------------------------------------------------------------ public API
    def chunk(self, title: str, body: str) -> list[ChunkDraft]:
        drafts: list[ChunkDraft] = []
        for section in self._sections(title, body):
            for start, end in self._section_chunk_spans(body, section):
                text = body[start:end]
                drafts.append(
                    ChunkDraft(
                        index=len(drafts),
                        text=text,
                        section_path=section.path,
                        heading_level=section.level,
                        token_count=self._count(text),
                        char_start=start,
                        char_end=end,
                    )
                )
        return drafts

    # ------------------------------------------------------------------ sections
    def _sections(self, title: str, body: str) -> list[_Section]:
        sections: list[_Section] = []
        stack: list[tuple[int, str]] = []
        current_path, current_level, content_start = title, 0, 0
        in_fence, fence_marker = False, ""
        offset = 0
        for line in body.splitlines(keepends=True):
            stripped = line.rstrip("\r\n")
            fence = _FENCE.match(stripped)
            if fence:
                marker = fence.group(1)[0]
                if not in_fence:
                    in_fence, fence_marker = True, marker
                elif marker == fence_marker:
                    in_fence = False
            heading = None if in_fence or fence else _HEADING.match(stripped)
            if heading:
                sections.append(_Section(current_path, current_level, content_start, offset))
                level = len(heading.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, heading.group(2).strip()))
                current_path = " > ".join(text for _, text in stack)
                current_level = level
                content_start = offset + len(line)
            offset += len(line)
        sections.append(_Section(current_path, current_level, content_start, len(body)))
        return sections

    # ------------------------------------------------------------------ blocks and units
    def _section_chunk_spans(self, body: str, section: _Section) -> list[tuple[int, int]]:
        start, end = self._trim(body, section.start, section.end)
        if start >= end:
            return []
        units: list[_Unit] = []
        for b_start, b_end in self._blocks(body, start, end):
            units.extend(self._split_to_units(body, b_start, b_end))
        return self._pack(body, units)

    @staticmethod
    def _trim(body: str, start: int, end: int) -> tuple[int, int]:
        segment = body[start:end]
        lead = len(segment) - len(segment.lstrip())
        trail = len(segment) - len(segment.rstrip())
        return start + lead, end - trail

    def _blocks(self, body: str, start: int, end: int) -> list[tuple[int, int]]:
        """Blank-line separated blocks; fenced code stays in one block."""
        blocks: list[tuple[int, int]] = []
        block_start: int | None = None
        block_end = start
        in_fence, fence_marker = False, ""
        offset = start
        for line in body[start:end].splitlines(keepends=True):
            stripped = line.strip()
            fence = _FENCE.match(line.rstrip("\r\n"))
            if fence:
                marker = fence.group(1)[0]
                if not in_fence:
                    in_fence, fence_marker = True, marker
                elif marker == fence_marker:
                    in_fence = False
            if not stripped and not in_fence:
                if block_start is not None:
                    blocks.append((block_start, block_end))
                    block_start = None
            else:
                if block_start is None:
                    block_start = offset
                block_end = offset + len(line.rstrip("\r\n"))
            offset += len(line)
        if block_start is not None:
            blocks.append((block_start, block_end))
        return blocks

    def _fits(self, body: str, start: int, end: int) -> bool:
        return self._count(body[start:end]) <= self.config.size_tokens

    def _split_to_units(self, body: str, start: int, end: int) -> list[_Unit]:
        """Return units that each fit in ``size_tokens`` (a single huge word excepted)."""
        if self._fits(body, start, end):
            return [_Unit(start, end)]
        lines = self._line_spans(body, start, end)
        if len(lines) > 1:
            return [u for s, e in lines for u in self._split_to_units(body, s, e)]
        sentences = self._sentence_spans(body, start, end)
        if len(sentences) > 1:
            return [u for s, e in sentences for u in self._split_to_units(body, s, e)]
        return self._word_windows(body, start, end)

    @staticmethod
    def _line_spans(body: str, start: int, end: int) -> list[tuple[int, int]]:
        spans, offset = [], start
        for line in body[start:end].splitlines(keepends=True):
            text = line.rstrip("\r\n")
            if text.strip():
                lead = len(text) - len(text.lstrip())
                spans.append((offset + lead, offset + len(text.rstrip())))
            offset += len(line)
        return spans

    @staticmethod
    def _sentence_spans(body: str, start: int, end: int) -> list[tuple[int, int]]:
        spans, last = [], start
        for m in _SENTENCE_BREAK.finditer(body, start, end):
            spans.append((last, m.start()))
            last = m.end()
        spans.append((last, end))
        return [(s, e) for s, e in spans if e > s]

    def _word_windows(self, body: str, start: int, end: int) -> list[_Unit]:
        words = [(start + m.start(), start + m.end()) for m in _WORD.finditer(body[start:end])]
        if not words:
            return []
        units: list[_Unit] = []
        i = 0
        while i < len(words):
            # largest j such that words[i:j] fits (binary search; at least one word)
            lo, hi = i + 1, len(words)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self._fits(body, words[i][0], words[mid - 1][1]):
                    lo = mid
                else:
                    hi = mid - 1
            j = lo
            units.append(_Unit(words[i][0], words[j - 1][1], pre_overlapped=True))
            if j >= len(words):
                break
            # step back by up to overlap_tokens worth of words, but always make progress
            k = j
            while k - 1 > i and self._count(body[words[k - 1][0] : words[j - 1][1]]) <= (
                self.config.overlap_tokens
            ):
                k -= 1
            i = max(k, i + 1) if self.config.overlap_tokens else j
        return units

    # ------------------------------------------------------------------ packing
    def _pack(self, body: str, units: list[_Unit]) -> list[tuple[int, int]]:
        size, overlap = self.config.size_tokens, self.config.overlap_tokens
        spans: list[tuple[int, int]] = []
        current: list[_Unit] = []

        def flush() -> None:
            if current:
                spans.append((current[0].start, current[-1].end))

        for unit in units:
            if unit.pre_overlapped:
                flush()
                current = []
                spans.append((unit.start, unit.end))
                continue
            if current and self._count(body[current[0].start : unit.end]) > size:
                flush()
                carry = self._carry(body, current, overlap)
                # drop carried units from the front until the new unit fits alongside them
                while carry and self._count(body[carry[0].start : unit.end]) > size:
                    carry = carry[1:]
                current = [*carry, unit]
            else:
                current.append(unit)
        flush()
        return spans

    def _carry(self, body: str, units: list[_Unit], overlap: int) -> list[_Unit]:
        """Longest suffix of ``units`` within ``overlap`` tokens, never the whole chunk."""
        if overlap <= 0 or len(units) < 2:
            return []
        carry: list[_Unit] = []
        for unit in reversed(units[1:]):  # units[0] is never carried -> real progress
            candidate = [unit, *carry]
            if self._count(body[candidate[0].start : candidate[-1].end]) > overlap:
                break
            carry = candidate
        return carry
