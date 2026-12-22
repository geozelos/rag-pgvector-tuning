"""Tests for EXPLAIN JSON vector index detection."""

from __future__ import annotations

from rag.explain_plan import vector_index_used_from_explain


def test_detects_hnsw_index_node() -> None:
    plan = [
        {
            "Plan": {
                "Node Type": "Index Scan",
                "Index Name": "chunks_embedding_hnsw",
                "Relation Name": "chunks",
            }
        }
    ]
    out = vector_index_used_from_explain(plan)
    assert out["vector_index_used"] is True
    assert "hnsw" in out["top_node"].lower()