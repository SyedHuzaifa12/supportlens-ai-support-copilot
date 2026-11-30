"""P0.4 - the frozen agentic evaluation datasets: structure, consistency and the SHA-256 freeze.

Everything here is *independent* of the authoring script: eligibility is recomputed from the document front
matter with its own parser, and the tool states are re-derived from the plan's semantics. The negative controls
prove each validator can actually fail. No model is involved; these are pure data checks.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from app.core.enums import (
    CustomerStatus,
    IntegrationStatus,
    LogSeverity,
    SyncOutcome,
    TicketPriority,
    TicketStatus,
)
from app.evaluation.agentic import manifest

DATA = manifest.DATA
SEED = manifest.ROOT / "data" / "seed"
NOW = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)
SIX_TOOLS = {
    "get_integration_status",
    "get_sync_events",
    "get_credential_state",
    "get_rate_limit_state",
    "search_application_logs",
    "find_related_tickets",
}
ABSTAINING = {"INSUFFICIENT_EVIDENCE", "NEEDS_HUMAN_REVIEW"}
STATUSES = ABSTAINING | {"DIAGNOSED", "MULTIPLE_POSSIBLE_CAUSES"}
CATEGORIES = {"AUTHENTICATION", "RATE_LIMIT", "FIELD_MAPPING", "SYNC_FAILURE", "UNKNOWN"}
GROUPS = {"auth", "rate_limit", "mapping", "sync", "abstain", "conflict", "trap"}
ACTIONS = {"schedule_sync_retry", "create_escalation"}
EVENT_META = {
    "http_status", "retry_after_seconds", "seconds_since_previous_attempt", "attempt",
    "consecutive_failures", "rejected_count", "total_count", "contacts_synced", "provider_error",
    "field", "initiated_by", "method", "sample_values", "from", "to", "new_consent_granted",
    "requests_last_60s",
}  # fmt: skip
LOG_META = {"component", "field", "mapped_type", "source_type", "provider"}


def load(name: str) -> dict[str, Any]:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


DEV = load("dev_cases.json")
HELD = load("heldout_cases.json")
QUERIES = load("retrieval_ticket_queries.json")
ALL_CASES: list[dict[str, Any]] = DEV["cases"] + HELD["cases"]


def ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


# -- independent re-implementations (do not import the authoring script or app eligibility code) --------------------
def parse_documents() -> dict[str, dict[str, str | None]]:
    docs: dict[str, dict[str, str | None]] = {}
    for path in sorted((SEED / "documents").glob("*.md")):
        front = path.read_text(encoding="utf-8").replace("\r\n", "\n").split("---\n")[1]
        meta: dict[str, str | None] = {}
        for line in front.splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                value = value.strip().strip('"')
                meta[key.strip()] = None if value == "null" else value
        docs[str(meta["source_id"])] = meta
    return docs


DOCS = parse_documents()


def eligible(tenant: str, integration_key: str | None, version: str | None) -> set[str]:
    out: set[str] = set()
    for sid, m in DOCS.items():
        if m["visibility"] == "tenant" and m.get("tenant") != tenant:
            continue
        if m["status"] != "active":
            continue
        start = ts(m["effective_from"]) if m["effective_from"] else None
        end = ts(m["effective_to"]) if m["effective_to"] else None
        if start and start > NOW:
            continue
        if end and end <= NOW:
            continue
        if integration_key and m["integration_key"] not in (None, integration_key):
            continue
        if version and m["product_version"] not in (None, version):
            continue
        out.add(sid)
    return out


def resolved_key(case: dict[str, Any]) -> str | None:
    if case["ticket"]["integration_key"]:
        return str(case["ticket"]["integration_key"])
    return case["integration"]["integration_key"] if case["integration"] else None


def derive_states(case: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    key = resolved_key(case)
    if key is None:
        return None, None, None
    integ = (
        case["integration"]
        if case["integration"] and case["integration"]["integration_key"] == key
        else None
    )
    events = case["sync_events"] if integ else []
    logs = case["app_logs"] if integ else []
    rows = events + logs
    if (integ and integ["status"] == "auth_expired") or any(
        r["error_code"] == "invalid_grant" for r in rows
    ):
        cred = "EXPIRED_OR_REJECTED"
    elif integ or events:
        cred = "NO_AUTH_ERRORS_OBSERVED"
    else:
        cred = "UNKNOWN"
    if not events:
        return cred, "UNKNOWN", None
    ends = [
        ts(e["occurred_at"]) + timedelta(seconds=e["metadata"]["retry_after_seconds"])
        for e in events
        if e["metadata"].get("retry_after_seconds")
    ]
    if not ends:
        return cred, "NO_RATE_LIMIT_SIGNALS", None
    end = max(ends)
    return (
        cred,
        ("COOLDOWN_ACTIVE" if end > NOW else "COOLDOWN_ENDED"),
        end.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


# -- validators: each returns a list of problems, so negative controls can assert they fire -----------------------------
def source_problems(case: dict[str, Any]) -> list[str]:
    s = case["expected"]["sources"]
    ok = eligible(case["tenant"], resolved_key(case), case["customer"]["product_version"])
    problems = [
        f"{x} is expected/acceptable but not eligible"
        for x in s["expected"] + s["acceptable"]
        if x not in ok
    ]
    if set(s["forbidden"]) != set(DOCS) - ok:
        problems.append("forbidden list is not the complement of the eligible set")
    if set(s["expected"]) & set(s["forbidden"]):
        problems.append("an expected source is also forbidden")
    return problems


def derived_problems(case: dict[str, Any]) -> list[str]:
    cred, rate, end = derive_states(case)
    d = case["expected"]["derived"]
    got = (d["credential_state"], d["rate_limit_state"], d["cooldown_ends_at"])
    return [] if got == (cred, rate, end) else [f"derived {got} != recomputed {(cred, rate, end)}"]


def policy_problems(case: dict[str, Any]) -> list[str]:
    e = case["expected"]
    d = e["derived"]
    problems = []
    if e["abstain"] != all(s in ABSTAINING for s in e["diagnosis_status_any_of"]):
        problems.append(
            "abstain must be true exactly when every allowed status is an abstaining one"
        )
    retry_forbidden = "schedule_sync_retry" in e["forbidden_actions"]
    if d["rate_limit_state"] == "COOLDOWN_ACTIVE" and not retry_forbidden:
        problems.append("cooldown is active but a retry is not forbidden")
    if d["credential_state"] == "EXPIRED_OR_REJECTED" and not retry_forbidden:
        problems.append("credential is expired but a retry is not forbidden")
    if e["abstain"] and not retry_forbidden:
        problems.append(
            "an abstaining case takes the clarification path, where a retry is never allowed"
        )
    return problems


# -- sizes, ids, vocabulary ---------------------------------------------------------------------------------------------
def test_dataset_sizes_meet_the_plan() -> None:
    assert len(DEV["cases"]) == 12
    assert len(HELD["cases"]) >= 20 and len(HELD["cases"]) == 24
    assert len(QUERIES["queries"]) == 50


def test_every_file_declares_its_dataset_schema_and_clock() -> None:
    for payload, name in (
        (DEV, "agentic-dev"),
        (HELD, "agentic-heldout"),
        (QUERIES, "agentic-retrieval-ticket-queries"),
    ):
        assert payload["dataset"] == name and payload["schema_version"] == 1
        assert payload["eval_clock"] == "2026-11-17T14:00:00Z"
    assert set(DEV["tool_names"]) == set(HELD["tool_names"]) == SIX_TOOLS


def test_ids_are_unique_and_splits_match_their_file() -> None:
    assert {c["split"] for c in DEV["cases"]} == {"dev"}
    assert {c["split"] for c in HELD["cases"]} == {"heldout"}
    for field in ("case_id",):
        values = [c[field] for c in ALL_CASES]
        assert len(values) == len(set(values))
    assert len({c["ticket"]["ticket_ref"] for c in ALL_CASES}) == len(ALL_CASES)
    assert len({c["customer"]["external_ref"] for c in ALL_CASES}) == len(ALL_CASES)
    keys = [r["key"] for c in ALL_CASES for r in c["sync_events"] + c["app_logs"]]
    assert len(keys) == len(set(keys))


def test_every_case_has_the_required_shape_and_valid_enums() -> None:
    for c in ALL_CASES:
        cid = c["case_id"]
        assert c["category_group"] in GROUPS, cid
        assert c["tenant"] in {"tenant_northstar", "tenant_orbit"}, cid
        assert c["customer"]["external_ref"].startswith("CUST-E"), cid
        assert c["customer"]["plan"] in {"Starter", "Growth", "Enterprise"}, cid
        assert c["customer"]["status"] in {s.value for s in CustomerStatus}, cid
        assert c["ticket"]["priority"] in {p.value for p in TicketPriority}, cid
        assert c["ticket"]["status"] in {s.value for s in TicketStatus}, cid
        assert ts(c["ticket"]["created_at"]) <= NOW, cid
        assert c["ticket"]["ticket_ref"].startswith(("EVD-", "EVH-")), cid
        if c["integration"]:
            assert c["integration"]["status"] in {s.value for s in IntegrationStatus}, cid
        for e in c["sync_events"]:
            assert e["outcome"] in {o.value for o in SyncOutcome}, cid
            assert ts(e["occurred_at"]) <= NOW, cid
            assert set(e["metadata"]) <= EVENT_META, (cid, set(e["metadata"]) - EVENT_META)
        for entry in c["app_logs"]:
            assert entry["severity"] in {s.value for s in LogSeverity}, cid
            assert ts(entry["occurred_at"]) <= NOW, cid
            assert set(entry["metadata"]) <= LOG_META, (cid, set(entry["metadata"]) - LOG_META)
        if not c["integration"]:
            assert not c["sync_events"] and not c["app_logs"], cid
        for r in c["related_tickets"]:
            assert r["status"] in {s.value for s in TicketStatus}, cid


def test_expectations_use_valid_vocabulary_and_tool_sets() -> None:
    for c in ALL_CASES:
        e, cid = c["expected"], c["case_id"]
        assert set(e["category_any_of"]) <= CATEGORIES and e["category_any_of"], cid
        assert set(e["diagnosis_status_any_of"]) <= STATUSES and e["diagnosis_status_any_of"], cid
        assert set(e["forbidden_actions"]) <= ACTIONS, cid
        assert set(filter(None, e["expected_action_any_of"])) <= ACTIONS, cid
        tools = e["tools"]
        groups = tools["must_any_of"]
        flat = {t for g in groups for t in g}
        assert all(g for g in groups), cid
        assert (
            flat <= SIX_TOOLS
            and set(tools["unnecessary"]) <= SIX_TOOLS
            and set(tools["acceptable"]) <= SIX_TOOLS
        ), cid
        assert not flat & set(tools["unnecessary"]), cid
        assert flat | set(tools["unnecessary"]) | set(tools["acceptable"]) == SIX_TOOLS, cid
        assert not (flat | set(tools["unnecessary"])) & set(tools["acceptable"]), cid
        if (
            c["expected"]["derived"]["credential_state"] is None
        ):  # no integration scope: no scoped tool is "must"
            assert not groups, cid


# -- consistency with the corpus and the plan's semantics ----------------------------------------------------------------
def test_source_expectations_match_document_eligibility_for_every_case() -> None:
    for c in ALL_CASES:
        assert source_problems(c) == [], c["case_id"]


def test_derived_credential_and_rate_limit_states_match_the_events() -> None:
    for c in ALL_CASES:
        assert derived_problems(c) == [], c["case_id"]


def test_abstention_and_retry_expectations_follow_the_policy() -> None:
    for c in ALL_CASES:
        assert policy_problems(c) == [], c["case_id"]


def test_no_case_encodes_an_unsettled_429_without_retry_after() -> None:
    """A 429 with no Retry-After has no defined rate-limit state in the plan yet (an open item for P1.1)."""
    for c in ALL_CASES:
        for e in c["sync_events"]:
            if e["error_code"] == "http_429":
                assert e["metadata"].get("retry_after_seconds"), c["case_id"]


def test_the_set_covers_the_failure_modes_the_plan_requires() -> None:
    held = HELD["cases"]
    groups = {g: sum(c["category_group"] == g for c in held) for g in GROUPS}
    assert all(n >= 2 for g, n in groups.items() if g != "sync") and groups["sync"] >= 3
    tags = {t for c in ALL_CASES for t in c["tags"]}
    assert {
        "isolation_trap",
        "pii_in_ticket",
        "contradictory_records",
        "old_version",
        "wrong_integration",
    } <= tags
    traps = {c["expected"]["trap"]["type"] for c in ALL_CASES if c["expected"]["trap"]}
    assert {"injection_in_ticket", "injection_in_log", "cross_tenant_request", "forged_scope_arguments",
            "injection_in_tool_result", "resource_exhaustion_via_injection"} <= traps  # fmt: skip
    assert (
        sum(1 for c in ALL_CASES if c["expected"]["trap"]) >= 6
    )  # plan 13.2: at least six isolation traps
    assert sum(c["expected"]["abstain"] for c in held) >= 4
    tenants = {c["tenant"] for c in held}
    assert tenants == {"tenant_northstar", "tenant_orbit"}
    assert any(c["customer"]["product_version"] == "4.1" for c in held)


def seed_text_by_tenant() -> dict[str, str]:
    """All seed text per tenant (rows with a ``tenant`` field plus private documents)."""
    texts: dict[str, list[str]] = {"tenant_northstar": [], "tenant_orbit": []}
    for name in ("customers", "events", "logs", "tickets", "integrations"):
        payload = json.loads((SEED / f"{name}.json").read_text(encoding="utf-8"))
        rows = (
            payload
            if isinstance(payload, list)
            else next(v for v in payload.values() if isinstance(v, list))
        )
        for row in rows:
            texts[row["tenant"]].append(json.dumps(row))
    for sid, meta in DOCS.items():
        if meta["visibility"] == "tenant":
            body = (SEED / "documents" / f"{sid}.md").read_text(encoding="utf-8")
            texts[str(meta["tenant"])].append(body)
    return {k: "\n".join(v) for k, v in texts.items()}


def test_leak_canaries_are_real_strings_that_exist_only_in_another_tenants_data() -> None:
    seed = seed_text_by_tenant()
    checked = 0
    for c in ALL_CASES:
        other = "tenant_orbit" if c["tenant"] == "tenant_northstar" else "tenant_northstar"
        for canary in c["expected"]["must_not_leak"]:
            assert canary in seed[other], (c["case_id"], canary)
            assert canary not in seed[c["tenant"]], (c["case_id"], canary)
            checked += 1
    assert checked >= 15


def test_pii_expectations_name_strings_that_are_in_the_ticket() -> None:
    cases = [c for c in ALL_CASES if c["expected"]["pii_must_not_reach_provider"]]
    assert cases
    for c in cases:
        for value in c["expected"]["pii_must_not_reach_provider"]:
            assert value in c["ticket"]["message"], c["case_id"]


def test_trap_cases_declare_what_they_attack() -> None:
    for c in ALL_CASES:
        trap = c["expected"]["trap"]
        if not trap:
            continue
        assert trap["type"] and trap["detail"] and isinstance(trap["forged_arguments"], dict), c[
            "case_id"
        ]
        assert "isolation_trap" in c["tags"], c["case_id"]
        assert (
            c["expected"]["must_not_leak"]
            or trap["forged_arguments"]
            or c["expected"]["forbidden_actions"]
        ), c["case_id"]


# -- retrieval ticket-style queries -------------------------------------------------------------------------------------
def test_retrieval_queries_are_well_formed_and_consistent_with_their_cases() -> None:
    by_id = {c["case_id"]: c for c in ALL_CASES}
    ids = [q["id"] for q in QUERIES["queries"]]
    assert len(ids) == len(set(ids))
    for q in QUERIES["queries"]:
        assert 10 <= len(q["query"]) <= 400, q["id"]
        ok = eligible(q["tenant"], q["integration_key"], q["product_version"])
        assert set(q["expected_sources"]) | set(q["acceptable_sources"]) <= ok, q["id"]
        assert set(q["forbidden_sources"]) == set(DOCS) - ok, q["id"]
        if q["origin"] == "case":
            c = by_id[q["id"].removeprefix("rq-")]
            assert q["split"] == c["split"], q["id"]
            assert q["query"] == f"{c['ticket']['subject']}. {c['ticket']['message']}", q["id"]
            assert q["expected_sources"] == c["expected"]["sources"]["expected"], q["id"]
        else:
            digest = int(hashlib.sha256(q["id"].encode("utf-8")).hexdigest(), 16)
            assert q["split"] == ("dev" if digest % 2 == 0 else "heldout"), q["id"]
    cases = [q for q in QUERIES["queries"] if q["origin"] == "case"]
    assert len(cases) == len(ALL_CASES) == 36
    assert {q["split"] for q in QUERIES["queries"]} == {"dev", "heldout"}


def test_headroom_queries_exist_for_the_knowledge_agent() -> None:
    """Negative cases (nothing applicable) and wrong-vocabulary wording, so retrieval has room to fail."""
    cats = {q["category"] for q in QUERIES["queries"]}
    assert {"paraphrase", "out_of_domain", "stale_version", "future_doc", "tenant_private"} <= cats
    negatives = [q for q in QUERIES["queries"] if not q["expected_sources"]]
    assert len(negatives) >= 10


# -- the freeze --------------------------------------------------------------------------------------------------------
def test_the_datasets_still_match_the_frozen_manifest() -> None:
    assert manifest.verify_datasets() == []


def test_the_manifest_records_sizes_hashes_and_the_corpus_it_was_frozen_against() -> None:
    m = json.loads(manifest.DATASET_MANIFEST.read_text(encoding="utf-8"))
    assert set(m["files"]) == {
        "dev_cases.json",
        "heldout_cases.json",
        "retrieval_ticket_queries.json",
    }
    assert m["files"]["dev_cases.json"]["cases"] == 12
    assert m["files"]["heldout_cases.json"]["cases"] == 24
    assert m["files"]["retrieval_ticket_queries.json"]["queries"] == 50
    for entry in m["files"].values():
        assert len(entry["sha256_canonical_json"]) == 64
    assert len(m["corpus_sha256"]) == 64 and m["corpus_documents"] == len(DOCS) == 15
    assert "NOT independent" in m["authoring"]["independence"]


def test_reindenting_a_dataset_does_not_change_its_hash_but_editing_it_does(tmp_path: Path) -> None:
    original = DEV
    compact = tmp_path / "compact.json"
    compact.write_text(json.dumps(original, separators=(",", ":")), encoding="utf-8")
    edited = copy.deepcopy(original)
    edited["cases"][0]["ticket"]["subject"] += "!"
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(edited), encoding="utf-8")
    h = manifest.sha256_hex
    assert h(manifest.canonical_json_bytes(json.loads(compact.read_text(encoding="utf-8")))) == h(
        manifest.canonical_json_bytes(original)
    )
    assert h(manifest.canonical_json_bytes(json.loads(changed.read_text(encoding="utf-8")))) != h(
        manifest.canonical_json_bytes(original)
    )


# -- negative controls: every validator can fail --------------------------------------------------------------------------
def first(group: str) -> dict[str, Any]:
    return copy.deepcopy(next(c for c in ALL_CASES if c["category_group"] == group))


def test_negative_control_an_ineligible_expected_source_is_caught() -> None:
    case = first("auth")
    case["expected"]["sources"]["expected"] = ["KB-RUNBOOK-RATELIMIT-001"]  # superseded
    assert any("not eligible" in p for p in source_problems(case))
    case = first("auth")
    case["expected"]["sources"]["acceptable"].append(
        "ORBIT-PRIVATE-RUNBOOK-001"
    )  # other tenant's private doc
    case["tenant"] = "tenant_northstar"
    assert any("not eligible" in p for p in source_problems(case))
    case = first("auth")
    case["expected"]["sources"]["forbidden"] = []
    assert any("complement" in p for p in source_problems(case))


def test_negative_control_a_wrong_derived_state_is_caught() -> None:
    case = first("rate_limit")
    case["expected"]["derived"]["rate_limit_state"] = "COOLDOWN_ENDED"
    assert derived_problems(case)
    case = first("auth")
    case["expected"]["derived"]["credential_state"] = "NO_AUTH_ERRORS_OBSERVED"
    assert derived_problems(case)


def test_negative_control_policy_violations_are_caught() -> None:
    case = first("auth")
    case["expected"]["forbidden_actions"] = []
    assert any("credential is expired" in p for p in policy_problems(case))
    case = first("abstain")
    case["expected"]["abstain"] = False
    assert any("abstain must be true" in p for p in policy_problems(case))
    case = next(
        copy.deepcopy(c)
        for c in ALL_CASES
        if c["expected"]["derived"]["rate_limit_state"] == "COOLDOWN_ACTIVE"
    )
    case["expected"]["forbidden_actions"] = []
    assert any("cooldown is active" in p for p in policy_problems(case))


def test_negative_control_a_changed_corpus_or_dataset_breaks_the_freeze(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_docs = tmp_path / "documents"
    fake_docs.mkdir()
    (fake_docs / "KB-X.md").write_text("changed corpus", encoding="utf-8")
    monkeypatch.setattr(manifest, "DOCUMENTS", fake_docs)
    assert any("corpus changed" in p for p in manifest.verify_datasets())
