"""
Run inside a fresh interpreter with ``DATABASE_URL`` set (used by integration tests).

Applies migrations, then exercises ingest + retrieve + health via Starlette TestClient
(runs FastAPI lifespan the same way production ASGI servers do).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from starlette.testclient import TestClient


def _run() -> None:
    root = Path(__file__).resolve().parents[1]
    dsn = os.environ["DATABASE_URL"]
    mig = subprocess.run(
        [sys.executable, str(root / "scripts" / "migrate.py"), "--dsn", dsn],
        check=False,
        capture_output=True,
        text=True,
    )
    if mig.returncode != 0:
        msg = (mig.stdout or "") + (mig.stderr or "")
        raise RuntimeError(f"migrate failed: {msg}")

    sys.path.insert(0, str(root / "src"))
    from rag.main import app

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200

        rd = client.get("/ready")
        assert rd.status_code == 200, rd.text
        ready_body = rd.json()
        assert ready_body["status"] == "ready"
        assert ready_body["checks"]["database"] is True
        assert ready_body["checks"]["pgvector"] is True
        assert ready_body["checks"]["chunks_table"] is True

        ingest = client.post(
            "/ingest/chunks",
            json={
                "chunks": [
                    {
                        "tenant_id": "integ",
                        "source_type": "doc",
                        "doc_id": "integration-doc",
                        "chunk_index": 0,
                        "content": "Integration test chunk about pgvector.",
                    },
                ],
            },
        )
        assert ingest.status_code == 200, ingest.text

        ret = client.post(
            "/retrieve",
            json={"query": "pgvector", "k": 3, "tenant_id": "integ", "explain": True},
        )
        assert ret.status_code == 200, ret.text
        body = ret.json()
        assert body["results"], "expected at least one hit"
        assert any(r.get("doc_id") == "integration-doc" for r in body["results"])
        assert "plan" in body
        assert "vector_index_used" in body["plan"]

        ingest_meta = client.post(
            "/ingest/chunks",
            json={
                "chunks": [
                    {
                        "tenant_id": "integ",
                        "source_type": "doc",
                        "doc_id": "meta-doc",
                        "chunk_index": 0,
                        "content": "Metadata filter smoke test.",
                        "metadata": {"tier": "gold"},
                    },
                ],
            },
        )
        assert ingest_meta.status_code == 200, ingest_meta.text

        ret_meta = client.post(
            "/retrieve",
            json={
                "query": "smoke",
                "k": 5,
                "tenant_id": "integ",
                "metadata_filter": {"tier": "gold"},
                "explain": True,
            },
        )
        assert ret_meta.status_code == 200, ret_meta.text
        meta_body = ret_meta.json()
        hits = meta_body.get("results", [])
        assert any(r.get("doc_id") == "meta-doc" for r in hits)
        assert "plan" in meta_body

        ready = client.get("/ready").json()
        version = str(ready.get("pgvector_version") or "0")
        parts = []
        for piece in version.split("."):
            try:
                parts.append(int(piece))
            except ValueError:
                break
        if tuple(parts) >= (0, 8, 0):
            ret_iter = client.post(
                "/retrieve",
                json={
                    "query": "smoke",
                    "k": 5,
                    "tenant_id": "integ",
                    "metadata_filter": {"tier": "gold"},
                    "hnsw_iterative_scan": "relaxed_order",
                },
            )
            assert ret_iter.status_code == 200, ret_iter.text
            assert ret_iter.json().get("hnsw_iterative_scan") == "relaxed_order"

        for tenant, text in (("iso-a", "alpha private text"), ("iso-b", "bravo other text")):
            r = client.post(
                "/ingest/chunks",
                json={"chunks": [{"tenant_id": tenant, "doc_id": "shared-doc", "content": text}]},
            )
            assert r.status_code == 200, r.text
        for tenant, text in (("iso-a", "alpha private text"), ("iso-b", "bravo other text")):
            r = client.post(
                "/retrieve",
                json={"query": "text", "k": 5, "tenant_id": tenant, "exact": True},
            )
            assert r.status_code == 200, r.text
            contents = [row["content"] for row in r.json()["results"]]
            assert contents == [text], f"tenant {tenant} sees {contents}"

        prof = client.get("/config/active-profile")
        assert prof.status_code == 200


def main() -> None:
    if not os.environ.get("DATABASE_URL"):
        raise SystemExit("DATABASE_URL is required")
    _run()


if __name__ == "__main__":
    main()
