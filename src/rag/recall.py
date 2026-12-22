"""Pure recall scoring: compare exact (oracle) vs approximate retrieve result lists."""

from __future__ import annotations

import json
from typing import Any

_SNIPPET_LEN = 80


def passage_key(row: dict[str, Any]) -> str:
    """Stable id for one retrieve hit. Prefer the chunk row id."""
    if row.get("id") is not None:
        return str(row["id"])
    doc_id = row.get("doc_id")
    if doc_id is not None:
        return f"{doc_id}:{row.get('chunk_index')}"
    return ""


def snippet(content: Any, *, max_len: int = _SNIPPET_LEN) -> str:
    text = str(content or "").replace("\n", " ").strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def compare_one(
    exact_rows: list[dict[str, Any]],
    fast_rows: list[dict[str, Any]],
    k: int,
    *,
    top_n: int = 3,
) -> dict[str, Any]:
    """Score how many exact top-k passage keys appear in the fast top-k list."""
    exact_slice = list(exact_rows)[:k]
    fast_keys = {passage_key(row) for row in list(fast_rows)[:k]}
    missed: list[dict[str, Any]] = []
    found = 0
    weight_found = 0.0
    weight_total = 0.0
    for rank, row in enumerate(exact_slice, start=1):
        weight_total += 1.0 / float(rank)
        key = passage_key(row)
        if key and key in fast_keys:
            found += 1
            weight_found += 1.0 / float(rank)
            continue
        missed.append(
            {
                "rank": rank,
                "doc_id": row.get("doc_id"),
                "chunk_index": row.get("chunk_index"),
                "snippet": snippet(row.get("content")),
            }
        )
    full_count = len(exact_slice)
    recall = (found / full_count) if full_count else 0.0
    weighted_recall = (weight_found / weight_total) if weight_total else 0.0
    top_n_missed = any(item["rank"] <= top_n for item in missed)
    return {
        "found": found,
        "full_count": full_count,
        "recall": round(recall, 6),
        "weighted_recall": round(weighted_recall, 6),
        "top_n": top_n,
        "top_n_missed": top_n_missed,
        "missed": missed,
    }


def load_questions_jsonl(
    raw: str,
    *,
    default_k: int | None = None,
    default_tenant_id: str | None = None,
    default_source_type: str | None = None,
    default_metadata_filter: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Parse JSONL question fixtures; per-line fields override CLI defaults."""
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {line_no}: expected a JSON object")
        query = row.get("query")
        if not query or not isinstance(query, str):
            raise ValueError(f"line {line_no}: missing non-empty string 'query'")
        qid = row.get("id")
        if qid is None:
            qid = f"q{line_no}"
        qid_s = str(qid)
        if qid_s in seen_ids:
            raise ValueError(f"line {line_no}: duplicate question id {qid_s!r}")
        seen_ids.add(qid_s)
        item: dict[str, Any] = {
            "id": qid_s,
            "query": query,
            "k": int(row["k"]) if "k" in row else default_k,
            "tenant_id": row.get("tenant_id", default_tenant_id),
            "source_type": row.get("source_type", default_source_type),
            "metadata_filter": row.get("metadata_filter", default_metadata_filter),
        }
        if item["k"] is None:
            raise ValueError(f"line {line_no}: set 'k' on the line or pass --k")
        out.append(item)
    if not out:
        raise ValueError("no questions found (file empty or comment-only)")
    return out