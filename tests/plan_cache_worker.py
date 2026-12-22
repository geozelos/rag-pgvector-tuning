"""
``exact=true`` must stay exact after the same SQL was used for fast search.

A generic prepared plan can ignore the later ``enable_indexscan=off`` setting.
The check talks to uvicorn over HTTP: Starlette's TestClient did not reuse the
cached plan on this corpus, while a normal server process did.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import asyncpg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag.embeddings import demo_embedding

DSN = os.environ.get("DATABASE_URL", "")
TENANT = "plan-cache"
ROWS = 80
QUERY = "PostgreSQL pgvector embedding metadata filter jsonb"
K = 10
ROOT = Path(__file__).resolve().parents[1]


def _migrate() -> None:
    mig = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "migrate.py"), "--dsn", DSN],
        check=False,
        capture_output=True,
        text=True,
    )
    if mig.returncode != 0:
        raise RuntimeError((mig.stdout or "") + (mig.stderr or ""))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _post(base: str, body: dict) -> dict:
    req = urllib.request.Request(
        base + "/retrieve",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _ids(payload: dict) -> list[int]:
    return [int(row["id"]) for row in payload["results"]]


async def _prepare_corpus() -> None:
    conn = await asyncpg.connect(DSN)
    try:
        await conn.execute("DELETE FROM chunks WHERE tenant_id = $1", TENANT)
        chunks = [
            (
                TENANT,
                "doc",
                f"plan-doc-{i}",
                0,
                f"note {i} about topic {i % 7} returns refunds shipping {i * 37 % 101}",
                json.dumps({"bench": True, "cluster": i % 5}),
                "[" + ",".join(f"{x:.8f}" for x in demo_embedding(
                    f"note {i} about topic {i % 7} returns refunds shipping {i * 37 % 101}",
                    768,
                )) + "]",
            )
            for i in range(ROWS)
        ]
        await conn.executemany(
            """
            INSERT INTO chunks (tenant_id, source_type, doc_id, chunk_index, content, metadata, embedding)
            VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::vector)
            """,
            chunks,
        )
        await conn.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw")
        await conn.execute(
            """
            CREATE INDEX chunks_embedding_hnsw ON chunks
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 6, ef_construction = 16)
            """
        )
        await conn.execute("ANALYZE chunks")
    finally:
        await conn.close()


async def _oracle_ids() -> list[int]:
    vec = "[" + ",".join(f"{x:.8f}" for x in demo_embedding(QUERY, 768)) + "]"
    conn = await asyncpg.connect(DSN)
    try:
        async with conn.transaction():
            await conn.execute("SELECT set_config('enable_indexscan', 'off', true)")
            await conn.execute("SELECT set_config('enable_bitmapscan', 'off', true)")
            await conn.execute("SELECT set_config('plan_cache_mode', 'force_custom_plan', true)")
            rows = await conn.fetch(
                "SELECT id FROM chunks ORDER BY embedding <=> $1::vector LIMIT $2",
                vec,
                K,
            )
        return [int(row["id"]) for row in rows]
    finally:
        await conn.close()


async def _restore_index() -> None:
    conn = await asyncpg.connect(DSN)
    try:
        await conn.execute("DELETE FROM chunks WHERE tenant_id = $1", TENANT)
        await conn.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw")
        await conn.execute(
            """
            CREATE INDEX chunks_embedding_hnsw ON chunks
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
            """
        )
    finally:
        await conn.close()


def _wait_ready(base: str, proc: subprocess.Popen[str]) -> None:
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited {proc.returncode}: {proc.stdout.read() if proc.stdout else ''}")
        try:
            with urllib.request.urlopen(base + "/ready", timeout=1) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.2)
    raise RuntimeError("uvicorn did not become ready")


def _run() -> None:
    if not DSN:
        raise SystemExit("DATABASE_URL is required")
    _migrate()
    import asyncio

    asyncio.run(_prepare_corpus())
    truth = asyncio.run(_oracle_ids())
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["DATABASE_URL"] = DSN
    env["EMBEDDING_BACKEND"] = "demo"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "rag.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        _wait_ready(base, proc)
        body = {"query": QUERY, "k": K}
        fast = _post(base, {**body, "hnsw_ef_search": 10})
        fast_ids = _ids(fast)
        if fast_ids == truth:
            raise AssertionError(
                "fast search already matched the oracle, so a cached exact plan would be invisible"
            )
        for _ in range(12):
            _post(base, {**body, "hnsw_ef_search": 10})
        exact = _post(base, {**body, "exact": True})
        exact_ids = _ids(exact)
        if exact_ids != truth:
            overlap = len(set(exact_ids) & set(truth)) / float(K)
            raise AssertionError(
                "exact=true did not return the sequential-scan oracle after fast queries: "
                f"recall {overlap:.2f}"
            )
        for _ in range(12):
            _post(base, {**body, "exact": True})
        later_fast = _ids(_post(base, {**body, "hnsw_ef_search": 10}))
        if later_fast == truth:
            raise AssertionError(
                "fast search returned the exact oracle after exact queries; "
                "the cached plan likely ignored enable_seqscan=off"
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        asyncio.run(_restore_index())


def main() -> None:
    _run()


if __name__ == "__main__":
    main()
