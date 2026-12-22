"""Shared test helpers (do not import ``rag.main`` at collection time)."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from rag.settings import Settings


class _FakeTransaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *args: object) -> bool:
        return False


class FakeConn:
    """Minimal asyncpg connection surface used by ``rag.main``."""

    def __init__(self) -> None:
        self.executemany = AsyncMock()
        self.execute = AsyncMock()
        self.fetch = AsyncMock(return_value=[])
        self.fetchval = AsyncMock(return_value=0)

    def transaction(self) -> _FakeTransaction:
        return _FakeTransaction()


class _Acquire:
    def __init__(self, conn: FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> FakeConn:
        return self._conn

    async def __aexit__(self, *args: object) -> bool:
        return False


class FakePool:
    def __init__(self, conn: FakeConn) -> None:
        self._conn = conn

    def acquire(self) -> _Acquire:
        return _Acquire(self._conn)

    async def close(self) -> None:
        return None


@pytest.fixture
def http_client_mock_db(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Any, FakeConn]]:
    """HTTP client with ``rag.main``'s ``asyncpg`` replaced (runs FastAPI lifespan via Starlette)."""
    import rag.main as main_mod

    conn = FakeConn()

    async def _create_pool(*_a: object, **_k: object) -> FakePool:
        return FakePool(conn)

    monkeypatch.setattr(main_mod, "asyncpg", SimpleNamespace(create_pool=_create_pool))

    from starlette.testclient import TestClient

    app = main_mod.create_app(main_mod._settings)
    with TestClient(app) as client:
        client.app.state.pgvector_version = "0.8.7"
        yield client, conn


@pytest.fixture
def http_client_mock_db_with_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Any, FakeConn]]:
    """Same as ``http_client_mock_db`` but ``RAG_API_KEY`` is enforced on protected routes."""
    import rag.main as main_mod

    settings = Settings(
        database_url="postgresql://mock/mock",
        api_key="test-secret-key",
        max_ingest_chunks_per_request=500,
    )
    conn = FakeConn()

    async def _create_pool(*_a: object, **_k: object) -> FakePool:
        return FakePool(conn)

    monkeypatch.setattr(main_mod, "asyncpg", SimpleNamespace(create_pool=_create_pool))

    from starlette.testclient import TestClient

    app = main_mod.create_app(settings)
    with TestClient(app) as client:
        client.app.state.pgvector_version = "0.8.7"
        yield client, conn
