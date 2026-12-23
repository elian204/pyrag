"""Tests against real databases. Skipped when the database is not running.

Postgres tests use a throwaway `pyrag_test` database, and Weaviate tests use a
throwaway collection, so your ingested documents are never touched.
"""

from dataclasses import replace
from pathlib import Path

import psycopg
import pytest

from pyrag.config import load_config
from pyrag.stores.base import StoredChunk
from pyrag.stores.postgres import PostgresStore
from pyrag.stores.weaviate import WeaviateStore

pytestmark = pytest.mark.integration

INIT_SQL = Path(__file__).parents[1] / "db" / "init.sql"


def vector(position):
    values = [0.0] * 768
    values[position] = 1.0
    return values


def chunks(*texts, kind="text"):
    return [
        StoredChunk(i, text, vector(i), {"type": kind}) for i, text in enumerate(texts)
    ]


@pytest.fixture(scope="module")
def postgres_store():
    config = load_config()
    try:
        admin = psycopg.connect(config.pg_dsn, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running")

    admin.execute("DROP DATABASE IF EXISTS pyrag_test WITH (FORCE)")
    admin.execute("CREATE DATABASE pyrag_test")
    dsn = replace(config, pg_db="pyrag_test").pg_dsn
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(INIT_SQL.read_text(encoding="utf-8"))

    store = PostgresStore(dsn)
    yield store
    store.close()
    admin.execute("DROP DATABASE pyrag_test WITH (FORCE)")
    admin.close()


@pytest.fixture(scope="module")
def weaviate_store():
    config = load_config()
    store = WeaviateStore(
        config.weaviate_host,
        config.weaviate_http_port,
        config.weaviate_grpc_port,
        "PyRagTest",
    )
    try:
        client = store._connect()
    except Exception:
        pytest.skip("Weaviate is not running")

    yield store
    client.collections.delete("PyRagTest")
    store.close()


@pytest.fixture(params=["postgres_store", "weaviate_store"])
def real_store(request):
    store = request.getfixturevalue(request.param)
    yield store
    store.delete_document("test/doc.md")


def test_store_round_trip(real_store):
    path = "test/doc.md"
    assert not real_store.has_document(path, "v1")

    real_store.upsert_document(
        path, "v1", chunks("the kraken", "a griffin"), {"kind": "text"}
    )
    assert real_store.has_document(path, "v1")
    assert not real_store.has_document(path, "v2")

    hit = real_store.search("griffin", vector(1), k=2)[0]
    assert (hit.source_path, hit.chunk_index, hit.text) == (path, 1, "a griffin")
    assert hit.metadata["type"] == "text"
    assert hit.document_metadata == {"kind": "text"}
    assert hit.ingested_at is not None

    real_store.upsert_document(path, "v2", chunks("a unicorn", kind="image"))
    assert not real_store.has_document(path, "v1")
    (hit,) = real_store.search("unicorn", vector(0), k=5)
    assert (hit.text, hit.metadata["type"]) == ("a unicorn", "image")

    real_store.delete_document(path)
    assert not real_store.has_document(path, "v2")


def test_failed_postgres_search_does_not_break_the_connection(postgres_store):
    path = "test/search-error.md"
    # Vectors are only compared (and the size checked) if something is stored.
    postgres_store.upsert_document(path, "v1", chunks("original"))

    with pytest.raises(psycopg.Error):
        postgres_store.search("anything", [1.0, 2.0], k=1)  # wrong vector size

    assert postgres_store.has_document(path, "v1")
    postgres_store.delete_document(path)


def test_failed_postgres_upsert_keeps_the_old_chunks(postgres_store):
    path = "test/rollback.md"
    postgres_store.upsert_document(path, "v1", chunks("original"))
    wrong_size = [StoredChunk(0, "replacement", [1.0, 2.0], {})]

    with pytest.raises(psycopg.Error):
        postgres_store.upsert_document(path, "v2", wrong_size)

    assert postgres_store.has_document(path, "v1")
    postgres_store.delete_document(path)
