"""Unit tests for rag.recall scoring and question loaders."""

from __future__ import annotations

import pytest

from rag import recall as recall_mod


def test_weighted_recall_weights_top_rank_higher() -> None:
    exact = [
        {"id": 1, "doc_id": "a", "chunk_index": 0, "content": "one"},
        {"id": 2, "doc_id": "b", "chunk_index": 0, "content": "two"},
    ]
    fast_hit_top = [{"id": 1}, {"id": 99}]
    fast_miss_top = [{"id": 99}, {"id": 2}]
    hit = recall_mod.compare_one(exact, fast_hit_top, 2, top_n=1)
    miss = recall_mod.compare_one(exact, fast_miss_top, 2, top_n=1)
    assert hit["recall"] == miss["recall"] == 0.5
    assert hit["weighted_recall"] > miss["weighted_recall"]
    assert hit["top_n_missed"] is False
    assert miss["top_n_missed"] is True


def test_load_questions_jsonl_merges_defaults() -> None:
    raw = '{"query": "hello"}\n{"query": "filtered", "metadata_filter": {"x": 1}, "k": 5}\n'
    rows = recall_mod.load_questions_jsonl(
        raw,
        default_k=10,
        default_tenant_id="demo",
    )
    assert rows[0]["id"] == "q1"
    assert rows[0]["k"] == 10
    assert rows[0]["tenant_id"] == "demo"
    assert rows[1]["k"] == 5
    assert rows[1]["metadata_filter"] == {"x": 1}


def test_load_questions_jsonl_empty_raises() -> None:
    with pytest.raises(ValueError, match="no questions"):
        recall_mod.load_questions_jsonl("# only comments\n", default_k=5)


def test_load_questions_jsonl_rejects_duplicate_ids() -> None:
    raw = '{"id": "same", "query": "one"}\n{"id": "same", "query": "two"}\n'
    with pytest.raises(ValueError, match="duplicate question id"):
        recall_mod.load_questions_jsonl(raw, default_k=5)


def test_load_questions_jsonl_rejects_generated_id_collision() -> None:
    raw = '{"query": "first"}\n{"id": "q1", "query": "second"}\n'
    with pytest.raises(ValueError, match="duplicate question id"):
        recall_mod.load_questions_jsonl(raw, default_k=5)