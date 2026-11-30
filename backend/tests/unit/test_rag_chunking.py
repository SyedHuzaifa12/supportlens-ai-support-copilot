"""Structure-aware chunking: sections, heading paths, packing, overlap, oversize handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.chunking import ChunkingConfig, MarkdownChunker
from app.seed.documents import load_seed_documents
from app.seed.loader import DEFAULT_SEED_DIR


def words(text: str) -> int:
    return len(text.split())


def chunker(size: int = 50, overlap: int = 10) -> MarkdownChunker:
    return MarkdownChunker(ChunkingConfig(size, overlap), words)


DOC = """# Title

Intro paragraph here.

## Symptoms
- first symptom
- second symptom

## Resolution

1. Confirm the evidence.
2. Reauthorise the connector.

### Do not
- retry blindly

## Escalation
Escalate to the team.
"""


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        ChunkingConfig(100, 100)
    with pytest.raises(ValueError):
        ChunkingConfig(100, -1)
    with pytest.raises(ValueError):
        ChunkingConfig(0, 0)


def test_sections_become_chunks_with_heading_paths() -> None:
    chunks = chunker().chunk("Title", DOC)
    assert [c.section_path for c in chunks] == [
        "Title",
        "Title > Symptoms",
        "Title > Resolution",
        "Title > Resolution > Do not",
        "Title > Escalation",
    ]
    assert [c.heading_level for c in chunks] == [1, 2, 2, 3, 2]
    assert [c.index for c in chunks] == [0, 1, 2, 3, 4]


def test_heading_lines_are_not_part_of_content_and_text_is_an_exact_slice() -> None:
    chunks = chunker().chunk("Title", DOC)
    for c in chunks:
        assert not c.text.lstrip().startswith("#")
        assert DOC[c.char_start : c.char_end] == c.text
    assert chunks[1].text == "- first symptom\n- second symptom"


def test_chunks_never_span_two_sections() -> None:
    small = chunker(size=1000, overlap=0).chunk("Title", DOC)  # huge budget: still split
    assert len(small) == 5
    joined = " ".join(c.text for c in small)
    assert "Escalate" in small[-1].text and "Escalate" not in small[0].text
    assert joined.count("Reauthorise") == 1


def test_sibling_heading_resets_path() -> None:
    chunks = chunker().chunk("T", "# T\n\n## A\n\nx one\n\n### A1\n\ny two\n\n## B\n\nz three\n")
    assert [c.section_path for c in chunks] == ["T > A", "T > A > A1", "T > B"]


def test_preamble_before_first_heading_uses_document_title() -> None:
    chunks = chunker().chunk("My Doc", "Some text before any heading.\n\n## Later\n\nmore text\n")
    assert chunks[0].section_path == "My Doc"
    assert chunks[0].text == "Some text before any heading."


def test_empty_sections_produce_no_chunks() -> None:
    chunks = chunker().chunk("T", "# T\n## Empty\n## Full\n\nreal content\n")
    assert [c.section_path for c in chunks] == ["T > Full"]


def test_hash_inside_fenced_code_is_not_a_heading() -> None:
    body = "# T\n\n## Run\n\n```bash\n# this is a comment, not a heading\necho hi\n```\n"
    chunks = chunker().chunk("T", body)
    assert [c.section_path for c in chunks] == ["T > Run"]
    assert "# this is a comment" in chunks[0].text


def test_fenced_code_with_blank_lines_stays_one_block() -> None:
    body = "# T\n\n```\nline one\n\nline two\n```\n"
    chunks = chunker(size=100, overlap=0).chunk("T", body)
    assert len(chunks) == 1 and "line one\n\nline two" in chunks[0].text


def test_table_is_kept_intact() -> None:
    body = "# T\n\n| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n"
    chunks = chunker().chunk("T", body)
    assert len(chunks) == 1 and chunks[0].text.count("|") == 12


def test_small_blocks_are_packed_up_to_the_size_limit() -> None:
    paragraphs = "\n\n".join(f"para {i} " + "w " * 9 for i in range(6))  # 11 words each
    chunks = chunker(size=25, overlap=0).chunk("T", f"# T\n\n{paragraphs}\n")
    assert len(chunks) == 3  # two 11-word paragraphs fit in 25, three do not
    assert all(c.token_count <= 25 for c in chunks)


def test_packing_respects_size_and_overlap_within_a_section() -> None:
    paragraphs = "\n\n".join(f"para{i} " + "w " * 9 for i in range(8))  # 10 words, 8 paras
    chunks = chunker(size=25, overlap=10).chunk("T", f"# T\n\n{paragraphs}\n")
    assert len(chunks) > 3
    assert all(c.token_count <= 25 for c in chunks)
    # consecutive chunks overlap (the tail paragraph of one starts the next) ...
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.char_start < a.char_end, "expected overlap between consecutive chunks"
        assert b.char_end > a.char_end, "every chunk must add new text"
    # ... and every paragraph is covered
    covered = " ".join(c.text for c in chunks)
    for i in range(8):
        assert f"para{i}" in covered


def test_zero_overlap_produces_disjoint_chunks() -> None:
    paragraphs = "\n\n".join(f"para{i} " + "w " * 9 for i in range(6))
    chunks = chunker(size=25, overlap=0).chunk("T", f"# T\n\n{paragraphs}\n")
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.char_start >= a.char_end


def test_overlap_never_crosses_a_section_boundary() -> None:
    body = "# T\n\n## A\n\n" + "\n\n".join(f"a{i} " + "w " * 9 for i in range(4)) + "\n\n## B\n\n"
    body += "\n\n".join(f"b{i} " + "w " * 9 for i in range(4)) + "\n"
    chunks = chunker(size=25, overlap=12).chunk("T", body)
    for c in chunks:
        assert not ("a3" in c.text and "b0" in c.text)
        assert c.section_path in {"T > A", "T > B"}


def test_oversize_list_is_split_by_lines() -> None:
    items = "\n".join(f"- item number {i} with some extra words" for i in range(30))  # 7 words
    chunks = chunker(size=30, overlap=0).chunk("T", f"# T\n\n{items}\n")
    assert len(chunks) > 1 and all(c.token_count <= 30 for c in chunks)
    assert all(c.text.startswith("- item") for c in chunks)  # split on line boundaries


def test_oversize_paragraph_is_split_by_sentences() -> None:
    sentences = " ".join(f"Sentence number {i} says something useful here." for i in range(20))
    chunks = chunker(size=30, overlap=0).chunk("T", f"# T\n\n{sentences}\n")
    assert len(chunks) > 1 and all(c.token_count <= 30 for c in chunks)
    assert all(c.text.rstrip().endswith(".") for c in chunks)


def test_oversize_unbroken_text_uses_word_windows_with_overlap() -> None:
    text = " ".join(f"w{i}" for i in range(200))  # one 200-word "sentence", no punctuation
    chunks = chunker(size=40, overlap=8).chunk("T", f"# T\n\n{text}\n")
    assert len(chunks) > 4
    assert all(c.token_count <= 40 for c in chunks)
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.char_start < a.char_end  # word-level overlap
    assert "w0" in chunks[0].text and "w199" in chunks[-1].text
    # nothing lost: every word appears in at least one chunk
    seen = {w for c in chunks for w in c.text.split()}
    assert seen == {f"w{i}" for i in range(200)}


def test_chunking_is_deterministic() -> None:
    a = chunker().chunk("Title", DOC)
    b = chunker().chunk("Title", DOC)
    assert a == b


def test_empty_body_yields_no_chunks() -> None:
    assert chunker().chunk("T", "") == []
    assert chunker().chunk("T", "# T\n") == []


def test_real_seed_documents_chunk_cleanly_at_production_settings() -> None:
    """All 15 seeded documents with 450/80: sections preserved, every chunk within budget."""
    docs = load_seed_documents(Path(DEFAULT_SEED_DIR) / "documents")
    cfg = ChunkingConfig(450, 80)
    total = 0
    for d in docs:
        chunks = MarkdownChunker(cfg, words).chunk(d.manifest.title, d.body)
        assert chunks, d.manifest.source_id
        assert all(c.token_count <= 450 for c in chunks)
        assert all(c.section_path.startswith(d.manifest.title) for c in chunks)
        total += len(chunks)
    assert 40 <= total <= 120  # sanity band: documents split by section, not by size
