"""Demo sweep helpers: applied ef_search must match the response, oracle ids are row ids."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "demo_latency_recall",
    Path(__file__).resolve().parents[1] / "scripts" / "demo_latency_recall.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_demo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_demo)


def test_recall_method_names_row_ids() -> None:
    assert _demo.RECALL_METHOD == "exact_seqscan_topk_row_id"


def test_require_applied_ef_rejects_mismatch() -> None:
    with pytest.raises(RuntimeError, match="hnsw_ef_search"):
        _demo._require_applied_ef({"hnsw_ef_search": 40}, 96)


def test_require_applied_ef_accepts_match() -> None:
    _demo._require_applied_ef({"hnsw_ef_search": 96}, 96)


def test_sync_readme_chart_replaces_only_marker_block(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "intro\n\n```text\nleave me\n```\n\n"
        "<!-- latency-recall-chart:start -->\n```text\nold chart\n```\n"
        "<!-- latency-recall-chart:end -->\n\nafter\n",
        encoding="utf-8",
    )
    _demo._sync_readme_chart("new chart\n", readme)
    text = readme.read_text(encoding="utf-8")
    assert "```text\nleave me\n```" in text
    assert "old chart" not in text
    assert "```text\nnew chart\n```" in text
    assert text.endswith("after\n")


def test_ascii_for_png_replaces_glyphs_the_bitmap_font_drops() -> None:
    raw = "ef_search → latency × recall |hit∩oracle| · █░"
    safe = _demo._ascii_for_png(raw)
    assert "→" not in safe
    assert "×" not in safe
    assert "∩" not in safe
    assert "█" not in safe
    assert "->" in safe
    assert "&" in safe
    assert "#" in safe


def test_sync_readme_chart_requires_markers(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("```text\nonly example\n```\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="latency-recall-chart"):
        _demo._sync_readme_chart("new chart", readme)
    assert "only example" in readme.read_text(encoding="utf-8")


def test_gold_queries_mix_two_topics() -> None:
    queries = [g["query"] for g in _demo._gold_queries()]
    assert len(queries) == 10
    assert "PostgreSQL pgvector embedding metadata filter jsonb" in queries


def test_default_ef_values_are_not_capped_by_default_k() -> None:
    assert min(_demo.DEFAULT_EF_VALUES) >= _demo.DEFAULT_K


def test_ascii_chart_shows_worst_question_next_to_mean() -> None:
    chart = _demo._ascii_chart(
        [{"hnsw_ef_search": 20, "p50_ms": 1.0, "recall_at_k": 0.9, "worst_recall_at_k": 0.5}]
    )
    assert "worst" in chart
    assert "0.900" in chart and "0.500" in chart


def test_wait_ready_retries_after_connection_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    class _Resp:
        status_code = 200

    def _get(*_a: object, **_k: object) -> _Resp:
        calls["n"] += 1
        if calls["n"] < 3:
            raise _demo.httpx.RemoteProtocolError("Server disconnected without sending a response")
        return _Resp()

    class _Client:
        def __init__(self, *_a: object, **_k: object) -> None:
            return None

        def __enter__(self) -> _Client:
            return self

        def __exit__(self, *_a: object) -> bool:
            return False

        def get(self, *_a: object, **_k: object) -> _Resp:
            return _get()

    monkeypatch.setattr(_demo.httpx, "Client", _Client)
    monkeypatch.setattr(_demo.time, "sleep", lambda _s: None)
    _demo._wait_ready("http://127.0.0.1:8000", None, 2.0, attempts=5)
    assert calls["n"] == 3


def test_readme_chart_matches_measured_asset() -> None:
    root = Path(__file__).resolve().parents[1]
    chart = (root / "docs" / "assets" / "latency-recall-chart.txt").read_text(encoding="utf-8").strip()
    readme = (root / "README.md").read_text(encoding="utf-8")
    start = readme.find("<!-- latency-recall-chart:start -->")
    end = readme.find("<!-- latency-recall-chart:end -->")
    assert start >= 0 and end > start
    block = readme[start:end]
    assert chart in block
    assert "0.955" not in readme
    assert "95%" not in readme


def test_makefile_integration_runs_plan_cache() -> None:
    makefile = Path(__file__).resolve().parents[1] / "Makefile"
    text = makefile.read_text(encoding="utf-8")
    block = text.split(".PHONY: integration", 1)[1].split(".PHONY:", 1)[0]
    assert "tests/test_integration_api.py" in block
    assert "tests/test_integration_plan_cache.py" in block


def test_makefile_demo_retries_ready_and_leaves_readme_alone() -> None:
    makefile = Path(__file__).resolve().parents[1] / "Makefile"
    text = makefile.read_text(encoding="utf-8")
    demo = text.split(".PHONY: demo", 1)[1].split(".PHONY:", 1)[0]
    assert "httpx.get" not in demo
    assert "--sync-readme" not in demo
    assert "--wait-only" in demo
