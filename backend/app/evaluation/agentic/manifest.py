"""Hash pinning for historical reports and frozen evaluation datasets (plan section 13.1).

``python -m app.evaluation.agentic.manifest pin-legacy``
    writes ``reports/agentic_v1/LEGACY_REPORTS.json``
``python -m app.evaluation.agentic.manifest freeze-datasets``
    writes ``data/evaluation/agentic/MANIFEST.json``
``python -m app.evaluation.agentic.manifest verify``
    re-computes every hash and fails on a mismatch

Both ``pin``/``freeze`` commands refuse to overwrite an existing file (a frozen file is frozen)
unless ``--force`` is given. Hash definitions are chosen to survive Git line-ending conversion on
Windows:

* text reports: SHA-256 of the bytes with ``\r\n`` normalised to ``\n``;
* JSON datasets: SHA-256 of the *canonical* JSON (sorted keys, no whitespace, UTF-8), so
  re-indenting the file does not change the hash but any change of content does;
* ``reports/day4_safety_mocked.json`` is rewritten by the Day 4 integration test at the end of
  every complete run, with a fresh ``generated_at`` and with the free-text ``detail`` of the
  concurrency check (``D-CONFLICT``) recording which of two simultaneous decisions won, a genuine
  race. It is therefore pinned by its *verdicts*: canonical JSON without ``generated_at`` and
  without any check ``detail``. Case identity, ``passed``, and each check's ``name``, ``metric``
  and ``ok`` stay locked, so every historical claim is protected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]  # backend/
REPORTS = ROOT / "reports"
AGENTIC_REPORTS = REPORTS / "agentic_v1"
LEGACY_MANIFEST = AGENTIC_REPORTS / "LEGACY_REPORTS.json"
DATA = ROOT / "data" / "evaluation" / "agentic"
DATASET_MANIFEST = DATA / "MANIFEST.json"
DOCUMENTS = ROOT / "data" / "seed" / "documents"

TEXT_MODE = "text_newline_normalized_sha256"
VERDICTS_MODE = "day4_json_canonical_sha256_verdicts_only"

#: The eight pre-existing evaluation reports (Day 2, 3, 4). Paths are relative to ``backend/``.
LEGACY_REPORT_FILES: dict[str, str] = {
    "reports/retrieval_eval.json": TEXT_MODE,
    "reports/retrieval_eval.md": TEXT_MODE,
    "reports/day3_workflow_eval.md": TEXT_MODE,
    "reports/day3_workflow_live.json": TEXT_MODE,
    "reports/day3_workflow_live_original_verdicts.json": TEXT_MODE,
    "reports/day3_workflow_mocked.json": TEXT_MODE,
    "reports/day4_safety_eval.md": TEXT_MODE,
    "reports/day4_safety_mocked.json": VERDICTS_MODE,
}

DATASET_FILES: dict[str, str] = {
    "dev_cases.json": "cases",
    "heldout_cases.json": "cases",
    "retrieval_ticket_queries.json": "queries",
}


# --------------------------------------------------------------------------------------------
# hashing
# --------------------------------------------------------------------------------------------
def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def text_sha256(path: Path) -> str:
    return sha256_hex(path.read_bytes().replace(b"\r\n", b"\n"))


def verdicts_sha256(path: Path) -> str:
    """Hash what a safety-evaluation report *claims*, ignoring its volatile parts.

    Dropped: the top-level ``generated_at`` and the free-text ``detail`` of every check (one of them
    records the winner of a real race). Kept: everything else, including every verdict.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("generated_at", None)
    for case in data.get("cases", []):
        for check in case.get("checks", []):
            check.pop("detail", None)
    return sha256_hex(canonical_json_bytes(data))


def report_sha256(rel_path: str, mode: str) -> str:
    path = ROOT / rel_path
    if mode == TEXT_MODE:
        return text_sha256(path)
    if mode == VERDICTS_MODE:
        return verdicts_sha256(path)
    raise ValueError(f"unknown hash mode {mode!r}")


def corpus_sha256() -> str:
    """One hash over every seed document (name + newline-normalised content), in name order."""
    lines = [f"{p.name}:{text_sha256(p)}" for p in sorted(DOCUMENTS.glob("*.md"))]
    return sha256_hex("\n".join(lines).encode("utf-8"))


def _git(*args: str) -> str | None:
    try:
        # fixed argv, no shell, a read-only git query
        out = subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


# --------------------------------------------------------------------------------------------
# builders
# --------------------------------------------------------------------------------------------
def build_legacy_manifest() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "purpose": (
            "Integrity pins for the eight evaluation reports that existed before the agentic "
            "upgrade. tests/unit/test_report_history_intact.py fails if any of them changes."
        ),
        "pinned_on": datetime.now(UTC).strftime("%Y-%m-%d"),
        "hash_modes": {
            TEXT_MODE: "SHA-256 of the file bytes with CRLF normalised to LF",
            VERDICTS_MODE: (
                "SHA-256 of the canonical JSON (sorted keys, compact) without the top-level "
                "'generated_at' and without any check 'detail'. "
                "tests/integration/test_day4_safety_eval.py rewrites this file at the end of every "
                "complete run, and the 'detail' of its D-CONFLICT check records the winner of a "
                "real race. Case identity, passed, and each check's name, metric and ok are locked."
            ),
        },
        "files": {
            rel: {"hash_mode": mode, "sha256": report_sha256(rel, mode)}
            for rel, mode in LEGACY_REPORT_FILES.items()
        },
    }


def _counts(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(i.get(key)) for i in items).items()))


def build_dataset_manifest() -> dict[str, Any]:
    files: dict[str, Any] = {}
    for name, items_key in DATASET_FILES.items():
        path = DATA / name
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data[items_key]
        entry: dict[str, Any] = {
            "dataset": data["dataset"],
            "sha256_canonical_json": sha256_hex(canonical_json_bytes(data)),
            items_key: len(items),
            "by_split": _counts(items, "split"),
        }
        group_key = "category_group" if items_key == "cases" else "category"
        entry["by_category"] = _counts(items, group_key)
        files[name] = entry
    prompt_dir = ROOT / "app" / "agents" / "prompts"
    return {
        "schema_version": 1,
        "frozen_on": datetime.now(UTC).strftime("%Y-%m-%d"),
        "eval_clock": "2026-11-17T14:00:00Z",
        "files": files,
        "corpus_sha256": corpus_sha256(),
        "corpus_documents": len(list(DOCUMENTS.glob("*.md"))),
        "prompt_files_at_freeze": sorted(p.name for p in prompt_dir.glob("*.md")),
        "git_head": _git("rev-parse", "HEAD"),
        "authoring": {
            "author": "the implementation agent (Claude), in a single session",
            "written_before": (
                "any Evidence, Knowledge, Supervisor or Critic prompt, any of the six evidence "
                "tools, or any evaluation runner existed in the repository (see "
                "prompt_files_at_freeze). The only agentic-upgrade code present at freeze time is "
                "the synthetic tool-calling smoke script (app/agents/smoke_tools.py, a one-tool "
                "test schema with no customer data) and these manifest helpers."
            ),
            "independence": (
                "NOT independent of the system's author: the same author wrote the code under "
                "test. Independence here means only that the cases were written before, and are "
                "never tuned against, the new agents."
            ),
        },
        "held_out_policy": (
            "heldout_cases.json and the held-out share of retrieval_ticket_queries.json are not "
            "used for prompt, threshold or scorer tuning, and are evaluated once per final arm. A "
            "scorer change after viewing held-out results is not allowed; if unavoidable both "
            "verdicts are kept."
        ),
        "dataset_change_policy": (
            "These files are frozen. Any change requires a new versioned dataset and manifest; the "
            "hashes above must keep matching for tests/unit/test_agentic_dataset_integrity.py to "
            "pass."
        ),
    }


# --------------------------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------------------------
def verify_legacy() -> list[str]:
    """Human-readable problems; empty means every pinned report is unchanged."""
    if not LEGACY_MANIFEST.exists():
        return [f"missing {LEGACY_MANIFEST.relative_to(ROOT)}"]
    pinned = json.loads(LEGACY_MANIFEST.read_text(encoding="utf-8"))["files"]
    problems: list[str] = []
    if set(pinned) != set(LEGACY_REPORT_FILES):
        problems.append(
            f"pinned file set differs: {sorted(set(pinned) ^ set(LEGACY_REPORT_FILES))}"
        )
    for rel, entry in pinned.items():
        path = ROOT / rel
        if not path.exists():
            problems.append(f"{rel}: file is missing")
            continue
        actual = report_sha256(rel, entry["hash_mode"])
        if actual != entry["sha256"]:
            problems.append(f"{rel}: hash changed ({entry['sha256'][:12]} -> {actual[:12]})")
    return problems


def verify_datasets() -> list[str]:
    if not DATASET_MANIFEST.exists():
        return [f"missing {DATASET_MANIFEST.relative_to(ROOT)}"]
    manifest = json.loads(DATASET_MANIFEST.read_text(encoding="utf-8"))
    problems: list[str] = []
    for name in DATASET_FILES:
        entry = manifest["files"].get(name)
        if entry is None:
            problems.append(f"{name}: not in the manifest")
            continue
        data = json.loads((DATA / name).read_text(encoding="utf-8"))
        actual = sha256_hex(canonical_json_bytes(data))
        if actual != entry["sha256_canonical_json"]:
            problems.append(
                f"{name}: hash changed ({entry['sha256_canonical_json'][:12]} -> {actual[:12]})"
            )
    if corpus_sha256() != manifest["corpus_sha256"]:
        problems.append("the seed document corpus changed since the datasets were frozen")
    return problems


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def _write_once(path: Path, payload: dict[str, Any], force: bool) -> None:
    if path.exists() and not force:
        raise SystemExit(
            f"{path} already exists and is frozen; pass --force to replace it deliberately"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluation.agentic.manifest",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("pin-legacy", "freeze-datasets"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--force", action="store_true", help="replace an existing manifest")
    sub.add_parser("verify")
    args = parser.parse_args(argv)

    if args.command == "pin-legacy":
        _write_once(LEGACY_MANIFEST, build_legacy_manifest(), args.force)
        return 0
    if args.command == "freeze-datasets":
        _write_once(DATASET_MANIFEST, build_dataset_manifest(), args.force)
        return 0
    problems = [*verify_legacy(), *verify_datasets()]
    for problem in problems:
        print(f"MISMATCH: {problem}", file=sys.stderr)
    print("OK: every pinned report and frozen dataset matches" if not problems else "FAILED")
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
