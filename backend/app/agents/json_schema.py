"""Turn a Pydantic model into a JSON Schema acceptable to Groq's strict structured outputs.

Strict mode wants a closed, fully-required object schema. Pydantic's own schema has ``$defs``
references, optional (defaulted) fields and length/size keywords, which strict mode rejects or
ignores. This converter:

* inlines ``$ref`` / ``$defs``;
* marks every property required and every object ``additionalProperties: false``;
* keeps ``minItems`` / ``maxItems``: Groq's strict mode accepts and *enforces* them (verified live
  on gpt-oss-120b, gpt-oss-20b and qwen3 - without it models occasionally returned a fourth search
  query and needed a repair call);
* drops keywords not verified against the provider (``minLength``, ``maxLength``, ``pattern``,
  ``default``, ...). **Every bound is still enforced by Pydantic after the response arrives**;
  the provider schema only steers generation, it is never the validation authority;
* optionally restricts evidence-ID array items to an ``enum`` of the IDs registered for the
  current run, so a model cannot even *emit* an ID it was not given.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

_DROPPED = frozenset(
    {
        "title",
        "default",
        "examples",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "pattern",
        "format",
        "uniqueItems",
    }
)
EVIDENCE_ID_FIELDS = frozenset(
    {
        "evidence_ids",
        "contrary_evidence_ids",
        "cited_evidence_ids",
        "cited_existing_evidence_ids",  # the Critic's verdict
    }
)


def _inline_refs(node: Any, defs: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            merged = copy.deepcopy(defs[name])
            merged.update({k: v for k, v in node.items() if k != "$ref"})
            return _inline_refs(merged, defs)
        return {k: _inline_refs(v, defs) for k, v in node.items()}
    if isinstance(node, list):
        return [_inline_refs(v, defs) for v in node]
    return node


def _strictify(node: Any, evidence_ids: list[str] | None, field_name: str | None = None) -> Any:
    if isinstance(node, list):
        return [_strictify(v, evidence_ids) for v in node]
    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in _DROPPED:
            continue
        if key == "properties":
            out[key] = {name: _strictify(v, evidence_ids, name) for name, v in value.items()}
        else:
            out[key] = _strictify(value, evidence_ids)

    if out.get("type") == "object" and "properties" in out:
        out["additionalProperties"] = False
        out["required"] = list(out["properties"])
    if (
        evidence_ids
        and field_name in EVIDENCE_ID_FIELDS
        and out.get("type") == "array"
        and isinstance(out.get("items"), dict)
    ):
        out["items"] = {"type": "string", "enum": list(evidence_ids)}
    return out


def translate_evidence_ids(node: Any, mapping: dict[str, str]) -> Any:
    """Map every value of every evidence-ID list in a (parsed JSON) structure through ``mapping``.

    Values not in the mapping are left untouched: a model that invents an ID still produces a
    value the registry will reject later; it is never silently mapped to something real.
    """
    if isinstance(node, dict):
        return {
            k: (
                [mapping.get(i, i) if isinstance(i, str) else i for i in v]
                if k in EVIDENCE_ID_FIELDS and isinstance(v, list)
                else translate_evidence_ids(v, mapping)
            )
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [translate_evidence_ids(i, mapping) for i in node]
    return node


def provider_json_schema(
    model: type[BaseModel], *, evidence_ids: Iterable[str] | None = None
) -> dict[str, Any]:
    """Strict-mode JSON Schema for ``model`` (see module docstring)."""
    schema = model.model_json_schema(mode="validation")
    defs = schema.pop("$defs", {})
    inlined = _inline_refs(schema, defs)
    ids = list(dict.fromkeys(evidence_ids)) if evidence_ids is not None else None
    result: dict[str, Any] = _strictify(inlined, ids)
    result.pop("$schema", None)
    return result
