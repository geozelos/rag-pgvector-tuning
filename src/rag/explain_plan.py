"""Interpret PostgreSQL EXPLAIN (FORMAT JSON) for vector index usage."""

from __future__ import annotations

from typing import Any


def _walk(node: dict[str, Any], *, hits: list[str]) -> None:
    node_type = str(node.get("Node Type") or "")
    relation = node.get("Relation Name")
    index_name = node.get("Index Name")
    label_parts = [node_type]
    if relation:
        label_parts.append(str(relation))
    if index_name:
        label_parts.append(f"via {index_name}")
    label = " ".join(label_parts)
    lowered = label.lower()
    if "hnsw" in lowered or "ivfflat" in lowered:
        hits.append(label)
    if "chunks_embedding_hnsw" in lowered or "chunks_embedding_ivfflat" in lowered:
        hits.append(label)
    for child in node.get("Plans") or []:
        if isinstance(child, dict):
            _walk(child, hits=hits)


def vector_index_used_from_explain(plan_json: Any) -> dict[str, Any]:
    """Return whether the plan tree mentions an HNSW/IVFFlat index on chunks."""
    hits: list[str] = []
    roots = plan_json if isinstance(plan_json, list) else [plan_json]
    for root in roots:
        if isinstance(root, dict):
            plan = root.get("Plan", root)
            if isinstance(plan, dict):
                _walk(plan, hits=hits)
    unique = list(dict.fromkeys(hits))
    used = len(unique) > 0
    top = unique[0] if unique else str(roots[0].get("Plan", {}).get("Node Type") if roots else "unknown")
    return {"vector_index_used": used, "top_node": top, "vector_index_nodes": unique}