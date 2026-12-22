"""HTTP API tests with a mocked PostgreSQL pool (no database required)."""

from __future__ import annotations

from collections import defaultdict, deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient


from rag.config_loader import AppYamlConfig


def test_health_ok(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ready_ok(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetchval = AsyncMock(side_effect=[1, True, "0.8.7", True])
    r = client.get("/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"database": True, "pgvector": True, "chunks_table": True}
    assert body["pgvector_version"] == "0.8.7"


def test_ready_503_when_pgvector_missing(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetchval = AsyncMock(side_effect=[1, False, True])
    r = client.get("/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["pgvector"] is False
    assert "failed" in body["detail"]


def test_ready_503_when_chunks_table_missing(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetchval = AsyncMock(side_effect=[1, True, False])
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["chunks_table"] is False


def test_ready_503_on_db_error(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetchval = AsyncMock(side_effect=RuntimeError("connection refused"))
    r = client.get("/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert "connection refused" in body["detail"]


def test_ingest_chunks_exceeds_limit_returns_413(
    http_client_mock_db: tuple[TestClient, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    import rag.main as main_mod

    monkeypatch.setattr(main_mod._settings, "max_ingest_chunks_per_request", 2)
    client, _conn = http_client_mock_db
    r = client.post(
        "/ingest/chunks",
        json={
            "chunks": [
                {"doc_id": "a", "chunk_index": 0, "content": "x"},
                {"doc_id": "b", "chunk_index": 0, "content": "y"},
                {"doc_id": "c", "chunk_index": 0, "content": "z"},
            ],
        },
    )
    assert r.status_code == 413
    assert "exceeds limit 2" in r.json()["detail"]


def test_ingest_requires_api_key_when_configured(http_client_mock_db_with_api_key: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db_with_api_key
    r = client.post(
        "/ingest/chunks",
        json={
            "chunks": [{"doc_id": "d1", "chunk_index": 0, "content": "hello"}],
        },
    )
    assert r.status_code == 401
    assert r.json()["detail"] == "invalid or missing API key"


def test_ingest_with_bearer_api_key(http_client_mock_db_with_api_key: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db_with_api_key
    r = client.post(
        "/ingest/chunks",
        headers={"Authorization": "Bearer test-secret-key"},
        json={
            "chunks": [{"doc_id": "d1", "chunk_index": 0, "content": "hello"}],
        },
    )
    assert r.status_code == 200
    assert conn.executemany.await_count >= 1


def test_ingest_with_x_api_key_header(http_client_mock_db_with_api_key: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db_with_api_key
    r = client.post(
        "/ingest/chunks",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "chunks": [{"doc_id": "d1", "chunk_index": 0, "content": "hello"}],
        },
    )
    assert r.status_code == 200
    assert conn.executemany.await_count >= 1


def test_empty_bearer_does_not_fallback_to_x_api_key(
    http_client_mock_db_with_api_key: tuple[TestClient, object],
) -> None:
    """Malformed Bearer (empty token) must not ignore Authorization and accept X-API-Key instead."""
    client, conn = http_client_mock_db_with_api_key
    r = client.post(
        "/ingest/chunks",
        headers={
            "Authorization": "Bearer ",
            "X-API-Key": "test-secret-key",
        },
        json={
            "chunks": [{"doc_id": "d1", "chunk_index": 0, "content": "hello"}],
        },
    )
    assert r.status_code == 401
    assert conn.executemany.await_count == 0


def test_health_and_ready_skip_api_key(http_client_mock_db_with_api_key: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db_with_api_key
    assert client.get("/health").status_code == 200
    conn.fetchval = AsyncMock(side_effect=[1, True, "0.8.7", True])
    assert client.get("/ready").status_code == 200


def test_active_profile(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    r = client.get("/config/active-profile")
    assert r.status_code == 200
    body = r.json()
    assert "active_profile_name" in body
    assert body["effective_hnsw_ef_search"] is not None


def test_ingest_empty_chunks_400(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    r = client.post("/ingest/chunks", json={"chunks": []})
    assert r.status_code == 400


def test_ingest_success(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    r = client.post(
        "/ingest/chunks",
        json={
            "chunks": [
                {
                    "tenant_id": "t1",
                    "source_type": "doc",
                    "doc_id": "d1",
                    "chunk_index": 0,
                    "content": "hello world",
                },
            ],
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["upserted"] == 1
    assert "duration_ms" in data
    assert conn.executemany.await_count >= 1


def test_ingest_db_error_400(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.executemany = AsyncMock(side_effect=RuntimeError("forced db error"))
    r = client.post(
        "/ingest/chunks",
        json={
            "chunks": [
                {
                    "doc_id": "d2",
                    "chunk_index": 0,
                    "content": "x",
                },
            ],
        },
    )
    assert r.status_code == 400
    assert r.json()["detail"] == "Ingest failed (see server logs)."


def test_retrieve_returns_results(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    row = {
        "id": 1,
        "doc_id": "d1",
        "chunk_index": 0,
        "content": "c1",
        "cosine_sim": 0.9,
    }
    conn.fetch = AsyncMock(return_value=[row])
    r = client.post("/retrieve", json={"query": "q", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["profile"]
    assert body["index_family"] == "hnsw"
    assert len(body["results"]) == 1
    assert body["results"][0]["doc_id"] == "d1"
    assert conn.fetch.await_count >= 1


def test_retrieve_with_filters(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetch = AsyncMock(return_value=[])
    r = client.post(
        "/retrieve",
        json={"query": "q", "k": 5, "tenant_id": "t", "source_type": "doc"},
    )
    assert r.status_code == 200
    call_args = conn.fetch.call_args
    sql = call_args[0][0]
    assert "tenant_id" in sql
    assert "source_type" in sql


def test_retrieve_tenant_id_only(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetch = AsyncMock(return_value=[])
    r = client.post("/retrieve", json={"query": "q", "k": 5, "tenant_id": "t"})
    assert r.status_code == 200
    sql = conn.fetch.call_args[0][0]
    assert "WHERE tenant_id = $3" in sql.replace("\n", " ")
    assert "source_type = $" not in sql


def test_retrieve_metadata_filter_in_sql(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetch = AsyncMock(return_value=[])
    r = client.post(
        "/retrieve",
        json={"query": "q", "k": 5, "metadata_filter": {"section": "intro"}},
    )
    assert r.status_code == 200
    sql = conn.fetch.call_args[0][0]
    assert "metadata @>" in sql


def test_retrieve_requires_tenant_when_enabled(
    http_client_mock_db: tuple[TestClient, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rag.main as main_mod

    monkeypatch.setattr(main_mod._settings, "require_tenant_id", True)
    client, _conn = http_client_mock_db
    r = client.post("/retrieve", json={"query": "q", "k": 3})
    assert r.status_code == 400
    assert "tenant_id" in r.json()["detail"].lower()


def test_rate_limit_returns_429(
    http_client_mock_db: tuple[TestClient, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rag.main as main_mod

    monkeypatch.setattr(main_mod._settings, "rate_limit_per_minute", 2)
    client, conn = http_client_mock_db
    client.app.state.rate_limit_buckets = defaultdict(deque)
    conn.fetch = AsyncMock(return_value=[])
    assert client.post("/retrieve", json={"query": "q", "k": 2}).status_code == 200
    assert client.post("/retrieve", json={"query": "q", "k": 2}).status_code == 200
    assert client.post("/retrieve", json={"query": "q", "k": 2}).status_code == 429


def test_retrieve_source_type_only(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetch = AsyncMock(return_value=[])
    r = client.post("/retrieve", json={"query": "q", "k": 5, "source_type": "doc"})
    assert r.status_code == 200
    sql = conn.fetch.call_args[0][0]
    assert "WHERE source_type = $3" in sql.replace("\n", " ")
    assert "tenant_id = $" not in sql


def test_telemetry_summary(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetchval = AsyncMock(return_value=42)
    r = client.get("/telemetry/summary")
    assert r.status_code == 200
    assert r.json()["corpus_chunks"] == 42


def test_patch_runtime_clear(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    client.patch("/config/runtime-search", json={"hnsw_ef_search": 48})
    r = client.patch("/config/runtime-search", json={"clear_overrides": True})
    assert r.status_code == 200
    assert r.json().get("cleared") is True


def test_patch_runtime_hnsw_override(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    r = client.patch("/config/runtime-search", json={"hnsw_ef_search": 44})
    assert r.status_code == 200
    assert r.json()["overrides"]["hnsw_ef_search"] == 44


def test_tuner_recommend_and_step(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    for _ in range(80):
        client.post("/retrieve", json={"query": "warmup", "k": 10})
    rec = client.post("/tuner/recommend")
    assert rec.status_code == 200
    assert "action" in rec.json()
    step = client.post("/tuner/step", params={"auto_apply": False})
    assert step.status_code == 200


def test_tuner_step_valueerror_returns_400(
    http_client_mock_db: tuple[TestClient, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _conn = http_client_mock_db
    tuner = client.app.state.tuner

    def _boom(*_a: object, **_k: object) -> None:
        raise ValueError("simulated")

    monkeypatch.setattr(tuner, "maybe_apply_from_recommendation", _boom)
    r = client.post("/tuner/step", params={"auto_apply": False})
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid tuner operation."


def test_patch_runtime_ivfflat_probes(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    r = client.patch("/config/runtime-search", json={"ivfflat_probes": 12})
    assert r.status_code == 200
    assert r.json()["overrides"]["ivfflat_probes"] == 12


def test_patch_runtime_hnsw_out_of_bounds(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    r = client.patch("/config/runtime-search", json={"hnsw_ef_search": 4})
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid runtime search override."


def test_retrieve_exact_disables_index_scan(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    r = client.post("/retrieve", json={"query": "q", "k": 3, "exact": True})
    assert r.status_code == 200
    body = r.json()
    assert body["exact"] is True
    assert body["hnsw_ef_search"] is None
    executed = " ".join(str(c.args[0]) for c in conn.execute.await_args_list)
    assert "plan_cache_mode" in executed
    assert "enable_indexscan" in executed
    assert "enable_bitmapscan" in executed


def test_retrieve_approx_disables_seqscan(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    r = client.post("/retrieve", json={"query": "q", "k": 3, "exact": False})
    assert r.status_code == 200
    assert r.json()["exact"] is False
    executed = " ".join(str(c.args[0]) for c in conn.execute.await_args_list)
    assert "plan_cache_mode" in executed
    assert "enable_seqscan" in executed


def test_retrieve_per_request_hnsw_ef_search_sets_session_and_echoes(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, conn = http_client_mock_db
    r = client.post("/retrieve", json={"query": "q", "k": 3, "hnsw_ef_search": 96})
    assert r.status_code == 200
    body = r.json()
    assert body["hnsw_ef_search"] == 96
    assert client.app.state.tuner.overrides.hnsw_ef_search is None
    executed = [(c.args[0], c.args[1] if len(c.args) > 1 else None) for c in conn.execute.await_args_list]
    assert any("hnsw.ef_search" in str(sql) and val == "96" for sql, val in executed)


def test_retrieve_per_request_hnsw_ef_search_wins_over_process_override(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, conn = http_client_mock_db
    patch = client.patch("/config/runtime-search", json={"hnsw_ef_search": 48})
    assert patch.status_code == 200
    r = client.post("/retrieve", json={"query": "q", "k": 3, "hnsw_ef_search": 96})
    assert r.status_code == 200
    assert r.json()["hnsw_ef_search"] == 96
    assert client.app.state.tuner.overrides.hnsw_ef_search == 48
    executed = [(c.args[0], c.args[1] if len(c.args) > 1 else None) for c in conn.execute.await_args_list]
    assert any("hnsw.ef_search" in str(sql) and val == "96" for sql, val in executed)


def test_retrieve_per_request_hnsw_ef_search_out_of_bounds(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, _conn = http_client_mock_db
    r = client.post("/retrieve", json={"query": "q", "k": 3, "hnsw_ef_search": 4})
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid runtime search override."


def test_retrieve_explain_includes_plan_summary(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    plan_json = [{"Plan": {"Node Type": "Index Scan", "Index Name": "chunks_embedding_hnsw"}}]
    conn.fetch = AsyncMock(
        side_effect=[
            [{"id": 1, "doc_id": "d", "chunk_index": 0, "content": "c", "metadata": {}, "cosine_sim": 0.9}],
            [{0: plan_json}],
        ]
    )
    r = client.post("/retrieve", json={"query": "q", "k": 3, "explain": True})
    assert r.status_code == 200
    body = r.json()
    assert body["plan"]["vector_index_used"] is True
    assert conn.fetch.await_count == 2
    first_sql = str(conn.fetch.await_args_list[0].args[0])
    second_sql = str(conn.fetch.await_args_list[1].args[0])
    assert not first_sql.startswith("EXPLAIN")
    assert second_sql.startswith("EXPLAIN")


def test_retrieve_iterative_scan_sets_session(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    r = client.post(
        "/retrieve",
        json={"query": "q", "k": 3, "hnsw_iterative_scan": "relaxed_order"},
    )
    assert r.status_code == 200
    assert r.json()["hnsw_iterative_scan"] == "relaxed_order"
    executed = [(c.args[0], c.args[1] if len(c.args) > 1 else None) for c in conn.execute.await_args_list]
    assert any("hnsw.iterative_scan" in str(sql) and val == "relaxed_order" for sql, val in executed)


def test_retrieve_iterative_scan_rejected_on_old_pgvector(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, _conn = http_client_mock_db
    client.app.state.pgvector_version = "0.7.4"
    r = client.post(
        "/retrieve",
        json={"query": "q", "k": 3, "hnsw_iterative_scan": "relaxed_order"},
    )
    assert r.status_code == 400
    assert "0.8.0" in r.json()["detail"]


def test_retrieve_exact_rejects_hnsw_ef_search(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, conn = http_client_mock_db
    r = client.post(
        "/retrieve",
        json={"query": "q", "k": 3, "exact": True, "hnsw_ef_search": 96},
    )
    assert r.status_code == 400
    assert "exact" in r.json()["detail"]
    conn.execute.assert_not_called()


def test_retrieve_hnsw_ef_search_rejected_on_ivfflat_profile(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, conn = http_client_mock_db
    client.app.state.tuner.profiles.active_profile = "high_qps_approximate"
    r = client.post("/retrieve", json={"query": "q", "k": 3, "hnsw_ef_search": 96})
    assert r.status_code == 400
    assert "hnsw" in r.json()["detail"].lower()
    conn.execute.assert_not_called()


def test_retrieve_without_ef_search_keeps_process_override(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, conn = http_client_mock_db
    patch = client.patch("/config/runtime-search", json={"hnsw_ef_search": 48})
    assert patch.status_code == 200
    r = client.post("/retrieve", json={"query": "q", "k": 3})
    assert r.status_code == 200
    assert r.json()["hnsw_ef_search"] == 48
    assert client.app.state.tuner.overrides.hnsw_ef_search == 48
    executed = [(c.args[0], c.args[1] if len(c.args) > 1 else None) for c in conn.execute.await_args_list]
    assert any("hnsw.ef_search" in str(sql) and val == "48" for sql, val in executed)


def test_retrieve_per_request_hnsw_ef_search_whitelist_denied(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, _conn = http_client_mock_db
    b = client.app.state.bundle
    client.app.state.bundle = AppYamlConfig(
        embedding=b.embedding,
        profiles_doc=b.profiles_doc,
        guardrails=b.guardrails.model_copy(update={"whitelist_runtime_params": []}),
    )
    r = client.post("/retrieve", json={"query": "q", "k": 3, "hnsw_ef_search": 44})
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid runtime search override."


def test_patch_runtime_ivfflat_probes_out_of_bounds(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    r = client.patch("/config/runtime-search", json={"ivfflat_probes": 99})
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid runtime search override."


def test_patch_runtime_whitelist_denied(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    b = client.app.state.bundle
    client.app.state.bundle = AppYamlConfig(
        embedding=b.embedding,
        profiles_doc=b.profiles_doc,
        guardrails=b.guardrails.model_copy(update={"whitelist_runtime_params": []}),
    )
    r = client.patch("/config/runtime-search", json={"hnsw_ef_search": 44})
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid runtime search override."


def test_ingest_chunk_content_too_long(
    http_client_mock_db: tuple[TestClient, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rag.main as main_mod

    monkeypatch.setattr(main_mod._settings, "max_chunk_content_chars", 5)
    client, _conn = http_client_mock_db
    r = client.post(
        "/ingest/chunks",
        json={"chunks": [{"doc_id": "d", "chunk_index": 0, "content": "123456"}]},
    )
    assert r.status_code == 422
    assert "5" in r.json()["detail"]


def test_ingest_chunk_limit_follows_create_app_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handlers must use ``req.app.state.settings``, not import-time ``_settings``."""
    import rag.main as main_mod
    from rag.settings import Settings

    from tests.conftest import FakeConn, FakePool

    conn = FakeConn()

    async def _create_pool(*_a: object, **_k: object) -> FakePool:
        return FakePool(conn)

    monkeypatch.setattr(main_mod, "asyncpg", SimpleNamespace(create_pool=_create_pool))

    low_limit = Settings(
        database_url="postgresql://mock/mock",
        max_chunk_content_chars=3,
        max_ingest_chunks_per_request=50,
    )
    app = main_mod.create_app(low_limit)
    with TestClient(app) as client:
        r = client.post(
            "/ingest/chunks",
            json={"chunks": [{"doc_id": "d", "chunk_index": 0, "content": "1234"}]},
        )
    assert r.status_code == 422
    assert "3" in r.json()["detail"]


def test_retrieve_query_too_long(
    http_client_mock_db: tuple[TestClient, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rag.main as main_mod

    monkeypatch.setattr(main_mod._settings, "max_retrieve_query_chars", 5)
    client, conn = http_client_mock_db
    conn.fetch = AsyncMock(return_value=[])
    r = client.post("/retrieve", json={"query": "123456", "k": 3})
    assert r.status_code == 422


def test_clear_ingest_backlog(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, _conn = http_client_mock_db
    r = client.post("/telemetry/ingest-backlog/clear")
    assert r.status_code == 200
    assert r.json()["status"] == "cleared"


def _ef_set_calls(conn: object) -> list[str]:
    return [c.args[1] for c in conn.execute.await_args_list if "hnsw.ef_search" in c.args[0]]


def test_retrieve_raises_default_ef_search_to_k(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    r = client.post("/retrieve", json={"query": "q", "k": 100})
    assert r.status_code == 200
    assert r.json()["hnsw_ef_search"] == 100
    assert "ef_search_below_k" not in r.json()
    assert _ef_set_calls(conn) == ["100"]
    assert client.app.state.tuner.overrides.hnsw_ef_search is None


def test_retrieve_keeps_explicit_ef_search_below_k_and_flags_it(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, conn = http_client_mock_db
    r = client.post("/retrieve", json={"query": "q", "k": 20, "hnsw_ef_search": 8})
    assert r.status_code == 200
    assert r.json()["hnsw_ef_search"] == 8
    assert r.json()["ef_search_below_k"] is True
    assert _ef_set_calls(conn) == ["8"]


def test_retrieve_iterative_scan_keeps_default_ef_search(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, conn = http_client_mock_db
    r = client.post(
        "/retrieve",
        json={"query": "q", "k": 100, "hnsw_iterative_scan": "relaxed_order"},
    )
    assert r.status_code == 200
    assert r.json()["hnsw_ef_search"] == 40
    assert "ef_search_below_k" not in r.json()


def test_ingest_upsert_key_includes_tenant(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    r = client.post("/ingest/chunks", json={"chunks": [{"doc_id": "d", "content": "c"}]})
    assert r.status_code == 200
    sql = conn.executemany.await_args.args[0]
    assert "ON CONFLICT (tenant_id, doc_id, chunk_index)" in sql


def test_retrieve_returns_metadata_as_object(http_client_mock_db: tuple[TestClient, object]) -> None:
    client, conn = http_client_mock_db
    conn.fetch = AsyncMock(
        return_value=[
            {
                "id": 1,
                "doc_id": "d1",
                "chunk_index": 0,
                "content": "c1",
                "metadata": '{"tier":"gold"}',
                "cosine_sim": 0.9,
            }
        ]
    )
    r = client.post("/retrieve", json={"query": "q", "k": 3})
    assert r.status_code == 200
    metadata = r.json()["results"][0]["metadata"]
    assert metadata == {"tier": "gold"}
    assert isinstance(metadata, dict)


def test_retrieve_embedding_failure_returns_503(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, _conn = http_client_mock_db

    class _Boom:
        async def embed(self, text: str, dim: int) -> list[float]:
            raise RuntimeError("embedding backend down")

        async def aclose(self) -> None:
            return None

    client.app.state.embedding_backend = _Boom()
    r = client.post("/retrieve", json={"query": "q", "k": 3})
    assert r.status_code == 503
    assert r.json()["detail"] == "Embedding provider failed (see server logs)."


def test_ingest_embedding_failure_returns_503(
    http_client_mock_db: tuple[TestClient, object],
) -> None:
    client, _conn = http_client_mock_db

    class _Boom:
        async def embed(self, text: str, dim: int) -> list[float]:
            raise RuntimeError("embedding backend down")

        async def aclose(self) -> None:
            return None

    client.app.state.embedding_backend = _Boom()
    r = client.post("/ingest/chunks", json={"chunks": [{"doc_id": "d", "content": "c"}]})
    assert r.status_code == 503
    assert r.json()["detail"] == "Embedding provider failed (see server logs)."
