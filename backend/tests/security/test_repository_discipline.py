"""Static guard: tenant-scoped repositories must not bypass the tenant predicate.

``Session.get`` and bare ``select(Model)`` ignore the tenant filter. This test fails the build if
either appears in a tenant-owned repository module, so the convention in
``app/db/repositories/base.py`` is enforced by CI rather than by code review alone.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[2] / "app" / "db" / "repositories"

# Modules that legitimately query without a tenant predicate, with the reason:
#   base.py      - defines the scoped helpers themselves
#   identity.py  - bootstraps identity (tenant discovery) before a tenant is known
#   knowledge.py - applies the explicit global-or-owned visibility predicate (visible_to)
#   telemetry.py - ReleaseEventRepository is global by design; scoped classes use _select()
#   platform.py  - Phase 5 job queue / worker heartbeats / global budget: cross-tenant by design,
#                  keyed by claimed job ids, never imported by an API route
#                  (tests/security/test_platform_repository_boundary.py)
EXEMPT = {"__init__.py", "base.py", "identity.py", "knowledge.py", "telemetry.py", "platform.py"}


def _repo_files() -> list[Path]:
    return sorted(p for p in REPO_DIR.glob("*.py") if p.name not in EXEMPT)


def test_the_guard_actually_covers_the_tenant_owned_repositories() -> None:
    names = {p.name for p in _repo_files()}
    assert {"tickets.py", "customers.py", "analysis.py", "saas.py"} <= names


@pytest.mark.parametrize("path", _repo_files(), ids=lambda p: p.name)
def test_no_unscoped_session_access(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offences: list[str] = []
    for node in ast.walk(tree):
        # self.session.get(...)  /  session.get(...)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "merge", "query"}
            and "session" in ast.unparse(node.func.value)
        ):
            offences.append(f"{path.name}:{node.lineno} {ast.unparse(node)[:60]}")
        # select(Model) built directly instead of self._select()
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "select"
        ):
            offences.append(f"{path.name}:{node.lineno} direct select()")
    assert not offences, (
        "tenant-owned repositories must build queries via self._select(): " + "; ".join(offences)
    )


def test_scoped_classes_in_telemetry_use_the_scoped_select() -> None:
    """telemetry.py is exempt as a file only because of ReleaseEventRepository; verify the
    tenant-scoped classes in it still go through ``self._select()``."""
    tree = ast.parse((REPO_DIR / "telemetry.py").read_text(encoding="utf-8"))
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        if cls.name == "ReleaseEventRepository":
            continue
        source = ast.unparse(cls)
        assert "self._select()" in source, cls.name
        assert "select(" not in source.replace("self._select(", ""), cls.name


def test_knowledge_repository_always_applies_the_visibility_predicate() -> None:
    tree = ast.parse((REPO_DIR / "knowledge.py").read_text(encoding="utf-8"))
    repo = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KnowledgeDocumentRepository"
    )
    source = ast.unparse(repo)
    assert source.count("self._visible_select()") >= 3
    assert "select(KnowledgeDocument)" in source  # only inside _visible_select
    assert source.count("select(KnowledgeDocument)") == 1
    assert "visible_to(self.tenant_id)" in source
