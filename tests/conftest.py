from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

# Isolate the tests from the developer's .env and documents. load_dotenv() never
# overrides variables that are already set, so set them before importing pyrag.
_TMP = Path(tempfile.mkdtemp(prefix="pyrag-tests-"))
os.environ.update(
    {
        "OPENAI_BASE_URL": "http://127.0.0.1:9/v1",  # nothing listens here
        "OPENAI_API_KEY": "test",
        "VECTOR_STORE": "postgres",
        "DOCUMENTS_DIR": str(_TMP / "documents"),
        "PROCESSED_DIR": str(_TMP / "documents" / "processed"),
        "SYSTEM_PROMPT_FILE": "",
        "EMBED_DIM": "768",
        "CHUNK_SIZE": "1000",
        "CHUNK_OVERLAP": "150",
        "TOP_K": "5",
    }
)

from pyrag.config import load_config  # noqa: E402
from pyrag.ingest import Ingestor  # noqa: E402
from pyrag.stores.base import SearchHit, VectorStore  # noqa: E402


class FakeStore(VectorStore):
    def __init__(self) -> None:
        self.documents: dict[str, dict] = {}

    def has_document(self, source_path, content_hash):
        doc = self.documents.get(source_path)
        return doc is not None and doc["hash"] == content_hash

    def upsert_document(self, source_path, content_hash, chunks, metadata=None):
        self.documents[source_path] = {
            "hash": content_hash,
            "chunks": chunks,
            "metadata": metadata or {},
        }

    def delete_document(self, source_path):
        self.documents.pop(source_path, None)

    def search(self, query_text, query_embedding, k):
        hits = [
            SearchHit(path, c.index, c.text, 0.9, dict(c.metadata))
            for path, doc in self.documents.items()
            for c in doc["chunks"]
        ]
        return hits[:k]

    def close(self):
        pass

    def texts(self) -> str:
        return "\n".join(c.text for d in self.documents.values() for c in d["chunks"])


class FakeEmbedder:
    def embed(self, texts):
        assert isinstance(texts, list), "embed() takes a list of strings"
        return [[float(len(t)), 1.0] for t in texts]


class FakeChat:
    def __init__(self) -> None:
        self.reply = "an answer"
        self.streamed: list[list[dict]] = []
        self.described: list[str] = []
        self.fail_describe = False

    def stream(self, messages):
        self.streamed.append([dict(m) for m in messages])
        yield self.reply

    def describe(self, model, prompt, image_path):
        if self.fail_describe:
            raise ValueError("cannot read image")
        self.described.append(image_path.name)
        return "a drawing of a kraken"


@pytest.fixture
def cfg(tmp_path):
    config = replace(
        load_config(),
        documents_dir=tmp_path / "documents",
        processed_dir=tmp_path / "documents" / "processed",
    )
    config.ensure_dirs()
    return config


@pytest.fixture
def store():
    return FakeStore()


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def chat():
    return FakeChat()


@pytest.fixture
def ingestor(cfg, store, embedder, chat):
    return Ingestor(cfg, store, embedder, chat=chat)
