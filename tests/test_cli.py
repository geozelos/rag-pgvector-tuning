"""Tests for rag.cli (mocked HTTP)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

import rag.cli as cli_mod


class _OkJsonResp:
    status_code = 200
    headers = {"content-type": "application/json"}

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        return None


class _ErrResp:
    def __init__(self, status_code: int, body: dict | str) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = {"content-type": "application/json"}
        self.text = json.dumps(body) if isinstance(body, dict) else str(body)

    def json(self) -> dict:
        if isinstance(self._body, dict):
            return self._body
        raise json.JSONDecodeError("msg", "", 0)

    def raise_for_status(self) -> None:
        import httpx

        raise httpx.HTTPStatusError("fail", request=MagicMock(), response=self)


def test_cli_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["--help"])
    assert exc.value.code == 0


def test_cli_retrieve_success(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            assert path == "/retrieve"
            assert json == {"query": "hello", "k": 3, "tenant_id": "t1"}
            return _OkJsonResp({"profile": "default", "results": []})

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["retrieve", "--query", "hello", "--k", "3", "--tenant-id", "t1"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["profile"] == "default"


def test_cli_retrieve_with_ef_search(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            captured["json"] = json
            return _OkJsonResp({"hnsw_ef_search": 96, "results": []})

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["retrieve", "--query", "hello", "--ef-search", "96"])
    assert code == 0
    assert captured["json"] == {"query": "hello", "k": 10, "hnsw_ef_search": 96}


def test_cli_retrieve_with_metadata_filter(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            captured["json"] = json
            return _OkJsonResp({"results": []})

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["retrieve", "--query", "hello", "--metadata-filter", '{"topic":"faq"}'])
    assert code == 0
    assert captured["json"] == {"query": "hello", "k": 10, "metadata_filter": {"topic": "faq"}}


def test_cli_tune_step_posts_auto_apply(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            captured["path"] = path
            captured["params"] = params
            return _OkJsonResp({"applied": False})

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["tune-step", "--auto-apply"])
    assert code == 0
    assert captured["path"] == "/tuner/step"
    assert captured["params"] == {"auto_apply": True}
    assert "applied" in json.loads(capsys.readouterr().out)


def test_cli_http_error_stderr(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _ErrResp:
            return _ErrResp(401, {"detail": "invalid or missing API key"})

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["retrieve", "--query", "x"])
    assert code == 1
    err = json.loads(capsys.readouterr().err)
    assert err["status_code"] == 401


def test_cli_invalid_metadata_filter_json_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, *a: object, **k: object) -> _OkJsonResp:
            calls.append("post")
            return _OkJsonResp({})

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["retrieve", "--query", "x", "--metadata-filter", "{bad"])
    assert exc.value.code == 2
    assert calls == []


def test_cli_ingest_from_file(tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "body.json"
    p.write_text(json.dumps({"chunks": [{"doc_id": "d", "chunk_index": 0, "content": "c"}]}), encoding="utf-8")

    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            assert path == "/ingest/chunks"
            assert json["chunks"][0]["doc_id"] == "d"
            return _OkJsonResp({"upserted": 1, "duration_ms": 1.0})

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["ingest", "--file", str(p)])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["upserted"] == 1


def test_compare_report_lists_missed_passages_by_exact_rank() -> None:
    exact = {
        "duration_ms": 14.2,
        "results": [
            {"id": 1, "doc_id": "doc-a", "chunk_index": 0, "content": "kept"},
            {"id": 2, "doc_id": "doc-a", "chunk_index": 2, "content": "first missed passage"},
            {"id": 3, "doc_id": "doc-c", "chunk_index": 0, "content": "also missed"},
        ],
    }
    fast = {
        "duration_ms": 1.1,
        "results": [
            {"id": 1, "doc_id": "doc-a", "chunk_index": 0, "content": "kept"},
            {"id": 9, "doc_id": "other", "chunk_index": 1, "content": "impostor"},
        ],
    }
    report = cli_mod.build_compare_report(
        query="where is the policy",
        k=10,
        ef_search=8,
        exact=exact,
        fast=fast,
    )
    assert report["found"] == 1
    assert report["full_count"] == 3
    assert report["fast_duration_ms"] == 1.1
    assert report["full_duration_ms"] == 14.2
    assert [m["rank"] for m in report["missed"]] == [2, 3]
    assert report["missed"][0]["doc_id"] == "doc-a"
    assert report["missed"][0]["chunk_index"] == 2
    assert report["missed"][0]["snippet"] == "first missed passage"


def test_compare_report_empty_exact_list() -> None:
    report = cli_mod.build_compare_report(
        query="nothing",
        k=10,
        ef_search=8,
        exact={"duration_ms": 2.0, "results": []},
        fast={"duration_ms": 1.0, "results": [{"id": 1, "doc_id": "x", "chunk_index": 0, "content": "nope"}]},
    )
    assert report["found"] == 0
    assert report["full_count"] == 0
    assert report["missed"] == []


def test_cli_compare_text_lists_missed(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[dict] = []

    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            assert path == "/retrieve"
            calls.append(json or {})
            if json and json.get("exact"):
                return _OkJsonResp(
                    {
                        "duration_ms": 14.2,
                        "results": [
                            {"id": 1, "doc_id": "doc-a", "chunk_index": 0, "content": "kept"},
                            {"id": 2, "doc_id": "doc-a", "chunk_index": 2, "content": "the missed bit"},
                        ],
                    }
                )
            return _OkJsonResp(
                {
                    "duration_ms": 1.1,
                    "results": [{"id": 1, "doc_id": "doc-a", "chunk_index": 0, "content": "kept"}],
                    "plan": {"vector_index_used": True, "top_node": "Index Scan chunks via chunks_embedding_hnsw"},
                }
            )

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(
        ["compare", "--query", "where is the policy", "--k", "10", "--ef-search", "8", "--tenant-id", "demo"]
    )
    assert code == 0
    assert calls[0]["exact"] is True
    assert "hnsw_ef_search" not in calls[0]
    assert calls[1]["hnsw_ef_search"] == 8
    assert calls[1].get("exact") is not True
    assert calls[0]["tenant_id"] == "demo"
    out = capsys.readouterr().out
    assert 'Question: "where is the policy"  k=10' in out
    assert "Fast search (ef_search=8): 1.1 ms" in out
    assert "Full search: 14.2 ms" in out
    assert "Found 1 of 2 passages" in out
    assert "recall" in out
    assert '#2 !  doc-a / chunk 2   "the missed bit"' in out


def test_cli_compare_http_error_stops(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[dict] = []

    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _ErrResp:
            calls.append(json or {})
            return _ErrResp(500, {"detail": "db down"})

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["compare", "--query", "q", "--ef-search", "8"])
    assert code == 1
    assert len(calls) == 1
    assert calls[0]["exact"] is True
    err = json.loads(capsys.readouterr().err)
    assert err["status_code"] == 500


def test_cli_recall_check_gate_passes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            assert path == "/retrieve"
            if json and json.get("exact"):
                return _OkJsonResp(
                    {
                        "duration_ms": 5,
                        "results": [{"id": 1}, {"id": 2}],
                    }
                )
            return _OkJsonResp(
                {
                    "duration_ms": 1,
                    "results": [{"id": 1}, {"id": 2}],
                    "plan": {"vector_index_used": True},
                }
            )

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)

    import os
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        f.write('{"id": "a", "query": "hello", "k": 2}\n')
        path = f.name
    try:
        code = cli_mod.main(
            ["recall-check", "--questions", path, "--ef-search", "8", "--min-recall", "0.5", "--json"]
        )
    finally:
        os.unlink(path)
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["mean_recall"] == 1.0
    assert payload["summary"]["questions"] == 1
    assert payload["summary"]["index_not_used"] == 0


def _write_questions(lines: list[str]) -> str:
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        f.write("\n".join(lines) + "\n")
        return f.name


def _plan_client(used_by_query: dict[str, bool], default_used: bool = True) -> type:
    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            if json and json.get("exact"):
                return _OkJsonResp({"duration_ms": 5, "results": [{"id": 1}]})
            used = used_by_query.get((json or {}).get("query"), default_used)
            return _OkJsonResp(
                {"duration_ms": 1, "results": [{"id": 1}], "plan": {"vector_index_used": used}}
            )

    return FakeClient


def _run_recall_check(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    client_cls: type,
    lines: list[str],
    *flags: str,
) -> tuple[int, str]:
    import os

    monkeypatch.setattr(cli_mod.httpx, "Client", client_cls)
    path = _write_questions(lines)
    try:
        code = cli_mod.main(["recall-check", "--questions", path, *flags])
    finally:
        os.unlink(path)
    return code, capsys.readouterr().out


_TWO_QUESTIONS = [
    '{"id": "ann", "query": "uses-index", "k": 1}',
    '{"id": "btree", "query": "filtered", "k": 1}',
]


def test_cli_recall_check_exact_plan_passes_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run_recall_check(
        monkeypatch,
        capsys,
        _plan_client({"filtered": False}),
        _TWO_QUESTIONS,
        "--min-recall",
        "0.9",
        "--json",
    )
    assert code == 0
    summary = json.loads(out)["summary"]
    assert summary["measured"] == 2
    assert summary["index_not_used"] == 1
    assert summary["mean_recall"] == 1.0


def test_cli_recall_check_require_index_fails_on_exact_plan(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run_recall_check(
        monkeypatch,
        capsys,
        _plan_client({"filtered": False}),
        _TWO_QUESTIONS,
        "--min-recall",
        "0.9",
        "--require-index",
    )
    assert code == 1
    assert "1 question(s) did not use the vector ANN index" in out


def test_cli_recall_check_sweep_recommends_nothing_without_index(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run_recall_check(
        monkeypatch,
        capsys,
        _plan_client({}, default_used=False),
        _TWO_QUESTIONS,
        "--sweep-ef",
        "8,40",
        "--min-recall",
        "0.9",
    )
    assert code == 0
    assert "No ef_search recommended" in out
    assert "Smallest ef_search" not in out


def test_cli_recall_check_fails_below_min_recall(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            if json and json.get("exact"):
                return _OkJsonResp({"duration_ms": 5, "results": [{"id": 1}, {"id": 2}]})
            return _OkJsonResp(
                {
                    "duration_ms": 1,
                    "results": [{"id": 1}],
                    "plan": {"vector_index_used": True},
                }
            )

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    import os

    path = _write_questions(['{"id": "a", "query": "hello", "k": 2}'])
    try:
        code = cli_mod.main(
            ["recall-check", "--questions", path, "--ef-search", "8", "--min-recall", "0.9", "--json"]
        )
    finally:
        os.unlink(path)
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["mean_recall"] == 0.5


def test_cli_recall_check_sweep_uses_weighted_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            if json and json.get("exact"):
                return _OkJsonResp({"duration_ms": 5, "results": [{"id": 1}, {"id": 2}]})
            ef = (json or {}).get("hnsw_ef_search")
            # ef 8 keeps rank 2 only (weighted recall low); ef 40 keeps both.
            results = [{"id": 1}, {"id": 2}] if ef == 40 else [{"id": 2}]
            return _OkJsonResp(
                {
                    "duration_ms": 1.5 if ef == 40 else 1.0,
                    "results": results,
                    "plan": {"vector_index_used": True},
                }
            )

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    import os

    path = _write_questions(['{"id": "a", "query": "hello", "k": 2}'])
    try:
        code = cli_mod.main(
            [
                "recall-check",
                "--questions",
                path,
                "--sweep-ef",
                "8,40",
                "--min-weighted-recall",
                "0.9",
                "--json",
            ]
        )
    finally:
        os.unlink(path)
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["smallest_ef_meeting_min_recall"] == 40
    assert payload["summary"]["questions"] == 1
    assert payload["summary"]["measured"] == 1
    assert payload["sweep"][0]["passed"] is False
    assert payload["sweep"][1]["passed"] is True


def test_cli_recall_check_duplicate_ids_exit_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    import os

    path = _write_questions(
        [
            '{"id": "dup", "query": "one", "k": 1}',
            '{"id": "dup", "query": "two", "k": 1}',
        ]
    )
    try:
        code = cli_mod.main(["recall-check", "--questions", path, "--json"])
    finally:
        os.unlink(path)
    assert code == 2
    err = json.loads(capsys.readouterr().err)
    assert "duplicate" in err["error"]


def test_cli_compare_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            if json and json.get("exact"):
                return _OkJsonResp({"duration_ms": 3, "results": []})
            return _OkJsonResp(
                {
                    "duration_ms": 1,
                    "results": [],
                    "plan": {"vector_index_used": True, "top_node": "hnsw"},
                }
            )

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["compare", "--query", "q", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "q"
    assert payload["found"] == 0
    assert payload["full_count"] == 0
    assert payload["missed"] == []
    assert payload["hnsw_ef_search"] == 40


def test_compare_text_explains_recall_ceiling_when_ef_below_k() -> None:
    exact = {"duration_ms": 5.0, "results": [{"id": i} for i in range(1, 21)]}
    fast = {"duration_ms": 1.0, "results": [{"id": i} for i in range(1, 9)]}
    report = cli_mod.build_compare_report(query="q", k=20, ef_search=8, exact=exact, fast=fast)
    assert report["recall_ceiling"] == 0.4
    text = cli_mod.format_compare_text(report)
    assert "recall cannot exceed 0.400" in text


def test_compare_report_no_ceiling_with_iterative_scan() -> None:
    exact = {"duration_ms": 5.0, "results": [{"id": i} for i in range(1, 21)]}
    report = cli_mod.build_compare_report(
        query="q", k=20, ef_search=8, exact=exact, fast=exact, iterative_scan="relaxed_order"
    )
    assert report["recall_ceiling"] is None


@pytest.mark.parametrize(("k", "expected_ef"), [(10, 40), (100, 100)])
def test_cli_compare_default_ef_search_is_never_below_k(
    monkeypatch: pytest.MonkeyPatch, k: int, expected_ef: int
) -> None:
    calls: list[dict] = []

    class FakeClient:
        def __init__(self, *a: object, **kw: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            calls.append(json or {})
            return _OkJsonResp({"duration_ms": 1, "results": []})

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    assert cli_mod.main(["compare", "--query", "q", "--k", str(k)]) == 0
    assert calls[1]["hnsw_ef_search"] == expected_ef


def test_cli_recall_check_reports_ef_below_k(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            if json and json.get("exact"):
                return _OkJsonResp({"duration_ms": 5, "results": [{"id": i} for i in range(1, 21)]})
            return _OkJsonResp(
                {
                    "duration_ms": 1,
                    "results": [{"id": i} for i in range(1, 9)],
                    "plan": {"vector_index_used": True},
                }
            )

    code, out = _run_recall_check(
        monkeypatch, capsys, FakeClient, ['{"id": "a", "query": "q", "k": 20}'], "--ef-search", "8"
    )
    assert code == 0
    assert "ef_search is below k for 1 question(s)" in out


def test_cli_retrieve_connect_error_exits_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import httpx

    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> None:
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["retrieve", "--query", "x"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Traceback" not in captured.err
    err = json.loads(captured.err)
    assert "connection refused" in err["error"]


def test_cli_recall_check_invalid_sweep_ef_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            raise AssertionError("recall-check must reject a bad --sweep-ef before HTTP")

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    path = _write_questions(['{"id": "a", "query": "q", "k": 2}'])
    try:
        code = cli_mod.main(["recall-check", "--questions", path, "--sweep-ef", "8,abc"])
    finally:
        import os

        os.unlink(path)
    captured = capsys.readouterr()
    assert code == 2
    assert "Traceback" not in captured.err
    err = json.loads(captured.err)
    assert err["error"] == "invalid_sweep_ef"


def test_cli_compare_omits_hnsw_knobs_on_ivfflat_profile(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict] = []

    class FakeClient:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def close(self) -> None:
            pass

        def get(self, path: str) -> _OkJsonResp:
            assert path == "/config/active-profile"
            return _OkJsonResp({"profile": {"index_family": "ivfflat"}})

        def post(self, path: str, json: dict | None = None, params: dict | None = None) -> _OkJsonResp:
            calls.append(json or {})
            if json and json.get("exact"):
                return _OkJsonResp(
                    {
                        "duration_ms": 8.0,
                        "results": [{"id": 1, "doc_id": "doc-a", "chunk_index": 0, "content": "kept"}],
                    }
                )
            return _OkJsonResp(
                {
                    "duration_ms": 1.0,
                    "index_family": "ivfflat",
                    "ivfflat_probes": 10,
                    "results": [{"id": 1, "doc_id": "doc-a", "chunk_index": 0, "content": "kept"}],
                    "plan": {"vector_index_used": True},
                }
            )

    monkeypatch.setattr(cli_mod.httpx, "Client", FakeClient)
    code = cli_mod.main(["compare", "--query", "q", "--k", "10", "--ef-search", "8"])
    assert code == 0
    assert calls[1].get("hnsw_ef_search") is None
    assert "hnsw_iterative_scan" not in calls[1]
    out = capsys.readouterr().out
    assert "Found 1 of 1 passages" in out


def test_recall_check_text_does_not_blame_index_when_all_retrieves_failed() -> None:
    summary = {"questions": 1, "measured": 0, "index_not_used": 0, "errors": 1}
    text = cli_mod.format_recall_check_text({"summary": summary, "sweep": [{"summary": summary}]})
    assert "No ef_search recommended" not in text
