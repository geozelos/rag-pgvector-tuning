"""Migration helper logic."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_migrate_module():
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / "migrate.py"
    spec = importlib.util.spec_from_file_location("migrate_cli", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_split_sql_strips_comments_and_splits_statements() -> None:
    mod = _load_migrate_module()
    sql = """
    -- comment
    CREATE TABLE a (id int);
    CREATE TABLE b (id int);
    """
    parts = mod.split_sql(sql)
    assert len(parts) == 2
    assert "CREATE TABLE a" in parts[0]


def test_split_sql_empty_and_comments_only() -> None:
    mod = _load_migrate_module()
    assert mod.split_sql("-- only\n") == []
    assert mod.split_sql("") == []


def test_split_sql_ignores_semicolon_inside_line_comment() -> None:
    mod = _load_migrate_module()
    sql = """
    -- production; 100 is a dev default.
    DROP INDEX IF EXISTS chunks_embedding_hnsw;
    CREATE INDEX chunks_embedding_ivfflat ON chunks USING ivfflat (embedding vector_cosine_ops);
    """
    parts = mod.split_sql(sql)
    assert parts == [
        "DROP INDEX IF EXISTS chunks_embedding_hnsw",
        "CREATE INDEX chunks_embedding_ivfflat ON chunks USING ivfflat (embedding vector_cosine_ops)",
    ]


def test_ivfflat_profile_sql_splits_into_drop_and_create() -> None:
    mod = _load_migrate_module()
    path = Path(__file__).resolve().parents[1] / "migrations" / "alternate" / "ivfflat_profile.sql"
    parts = mod.split_sql(path.read_text(encoding="utf-8"))
    assert parts[0].startswith("DROP INDEX IF EXISTS chunks_embedding_hnsw")
    assert parts[1].startswith("DROP INDEX IF EXISTS chunks_embedding_ivfflat")
    assert parts[2].startswith("CREATE INDEX chunks_embedding_ivfflat")
    assert all("dev default" not in stmt for stmt in parts)
