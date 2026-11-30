"""P0.1 - the eight pre-existing evaluation reports must never change (plan section 13.1).

The pins live in ``reports/agentic_v1/LEGACY_REPORTS.json``. The negative controls below prove the check
can actually fail, so a green result means something.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evaluation.agentic import manifest

#: Spelled out here on purpose: shrinking the pinned set must be a visible, reviewed change.
EXPECTED_PINNED = {
    "reports/retrieval_eval.json",
    "reports/retrieval_eval.md",
    "reports/day3_workflow_eval.md",
    "reports/day3_workflow_live.json",
    "reports/day3_workflow_live_original_verdicts.json",
    "reports/day3_workflow_mocked.json",
    "reports/day4_safety_eval.md",
    "reports/day4_safety_mocked.json",
}


def test_exactly_the_eight_legacy_reports_are_pinned() -> None:
    assert set(manifest.LEGACY_REPORT_FILES) == EXPECTED_PINNED
    pinned = json.loads(manifest.LEGACY_MANIFEST.read_text(encoding="utf-8"))["files"]
    assert set(pinned) == EXPECTED_PINNED
    for rel in EXPECTED_PINNED:
        assert (manifest.ROOT / rel).is_file(), f"{rel} is missing"


def test_every_legacy_report_still_matches_its_pinned_hash() -> None:
    assert manifest.verify_legacy() == []


def test_the_manifest_records_a_well_formed_sha256_for_each_file() -> None:
    pinned = json.loads(manifest.LEGACY_MANIFEST.read_text(encoding="utf-8"))["files"]
    for rel, entry in pinned.items():
        assert len(entry["sha256"]) == 64 and set(entry["sha256"]) <= set("0123456789abcdef"), rel
        assert entry["hash_mode"] in {manifest.TEXT_MODE, manifest.VERDICTS_MODE}, rel


# -- negative controls: the checks can fail ---------------------------------------------------------------------------
def test_a_one_character_change_to_a_text_report_changes_the_hash(tmp_path: Path) -> None:
    original = tmp_path / "a.md"
    original.write_bytes(b"# Report\nHit@1 0.95\n")
    changed = tmp_path / "b.md"
    changed.write_bytes(b"# Report\nHit@1 0.96\n")
    assert manifest.text_sha256(original) != manifest.text_sha256(changed)


def test_line_ending_conversion_alone_does_not_change_a_text_hash(tmp_path: Path) -> None:
    lf = tmp_path / "lf.md"
    crlf = tmp_path / "crlf.md"
    lf.write_bytes(b"line one\nline two\n")
    crlf.write_bytes(b"line one\r\nline two\r\n")
    assert manifest.text_sha256(lf) == manifest.text_sha256(crlf)


def _day4_like(detail: str = "rejected", ok: bool = True, passed: bool = True) -> dict[str, object]:
    return {
        "kind": "mocked",
        "generated_at": "2026-11-19 13:58 UTC",
        "cases": [
            {
                "id": "D-CONFLICT",
                "title": "Approve and reject sent at the same moment",
                "passed": passed,
                "error": None,
                "checks": [
                    {
                        "name": "exactly one winner",
                        "metric": "dup",
                        "ok": True,
                        "detail": "1 winner",
                    },
                    {
                        "name": "effect matches the winner",
                        "metric": "dup",
                        "ok": ok,
                        "detail": detail,
                    },
                ],
            }
        ],
    }


def _hash_of(tmp_path: Path, payload: dict[str, object], name: str) -> str:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest.verdicts_sha256(path)


def test_the_day4_pin_ignores_the_racy_detail_and_timestamp_but_not_a_verdict(
    tmp_path: Path,
) -> None:
    """The Day 4 test rewrites this file each run; the D-CONFLICT detail records a real race."""
    base = _hash_of(tmp_path, _day4_like(), "base")
    # ...volatile parts: a new timestamp, and the other racer winning
    restamped = {**_day4_like(), "generated_at": "2027-01-01 00:00 UTC"}
    assert _hash_of(tmp_path, restamped, "restamped") == base
    assert _hash_of(tmp_path, _day4_like(detail="executed"), "other_winner") == base
    # ...but every verdict and identity is locked
    assert _hash_of(tmp_path, _day4_like(ok=False), "check_flipped") != base
    assert _hash_of(tmp_path, _day4_like(passed=False), "case_flipped") != base
    renamed = _day4_like()
    renamed["cases"][0]["checks"][1]["name"] = "something else"  # type: ignore[index]
    assert _hash_of(tmp_path, renamed, "renamed") != base
    dropped = _day4_like()
    dropped["cases"][0]["checks"].pop()  # type: ignore[index]
    assert _hash_of(tmp_path, dropped, "dropped") != base
    emptied = _day4_like()
    emptied["cases"] = []
    assert _hash_of(tmp_path, emptied, "emptied") != base


def test_verify_reports_a_tampered_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point the verifier at a copy of the manifest and a tampered report: it must complain."""
    report = tmp_path / "reports" / "x.md"
    report.parent.mkdir(parents=True)
    report.write_text("original\n", encoding="utf-8")
    pinned = {
        "reports/x.md": {"hash_mode": manifest.TEXT_MODE, "sha256": manifest.text_sha256(report)}
    }
    fake_manifest = tmp_path / "LEGACY_REPORTS.json"
    fake_manifest.write_text(json.dumps({"files": pinned}), encoding="utf-8")
    monkeypatch.setattr(manifest, "ROOT", tmp_path)
    monkeypatch.setattr(manifest, "LEGACY_MANIFEST", fake_manifest)
    monkeypatch.setattr(manifest, "LEGACY_REPORT_FILES", {"reports/x.md": manifest.TEXT_MODE})

    assert manifest.verify_legacy() == []
    report.write_text("tampered\n", encoding="utf-8")
    problems = manifest.verify_legacy()
    assert len(problems) == 1 and "reports/x.md" in problems[0] and "hash changed" in problems[0]
    report.unlink()
    assert "file is missing" in manifest.verify_legacy()[0]


def test_pin_and_freeze_refuse_to_overwrite_an_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "frozen.json"
    target.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="frozen"):
        manifest._write_once(target, {"a": 1}, force=False)
    assert target.read_text(encoding="utf-8") == "{}"
    manifest._write_once(target, {"a": 1}, force=True)  # a deliberate replacement is possible
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
