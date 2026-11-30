"""The cross-tenant platform repository (job queue, worker registry, global budget) is never reachable
from an API route, and its tenant-facing neighbours keep the scoped-select discipline."""

from __future__ import annotations

import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    return names


def test_no_api_route_imports_the_platform_repository() -> None:
    offenders = [
        p.name for p in (APP / "api").rglob("*.py") if "app.db.repositories.platform" in _imports(p)
    ]
    assert not offenders, offenders


def test_platform_repository_importers_are_the_expected_ones() -> None:
    importers = {
        str(p.relative_to(APP)).replace("\\", "/")
        for p in APP.rglob("*.py")
        if "app.db.repositories.platform" in _imports(p)
    }
    assert importers <= {
        "worker/runner.py",
        "services/usage_service.py",
        "services/health_service.py",
    }, importers
