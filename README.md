# pyrag

A small local RAG (retrieval-augmented generation) application in Python.
It talks to any OpenAI-compatible API, and is set up for a local
[Ollama](https://ollama.com) server by default. Documents are chunked,
embedded, and stored in Postgres with [pgvector](https://github.com/pgvector/pgvector).

**Status:** early stage. Streaming chat, document ingestion and vector retrieval
(`query.retrieve()` / `PostgresStore.search()`) work; the chat command does not
use the retrieved documents yet.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- [Docker](https://www.docker.com/) (for Postgres + pgvector)
- A running Ollama server with the models pulled:
  ```powershell
  ollama pull qwen3:4b
  ollama pull nomic-embed-text
  ```

## Setup

```powershell
uv sync
docker compose up -d postgres
```

Create a `.env` file in the project root (it is gitignored):

```
OPENAI_BASE_URL=http://localhost:11434/v1
CHAT_MODEL=qwen3:4b
```

| Variable            | Default                | Description                                                       |
| ------------------- | ---------------------- | ----------------------------------------------------------------- |
| `OPENAI_BASE_URL`   | _(OpenAI API)_         | Base URL of an OpenAI-compatible server. Set it for Ollama.       |
| `OPENAI_API_KEY`    | `unused-local`         | API key. Not needed for Ollama; required for the real OpenAI API  |
| `CHAT_MODEL`        | `gemma3:latest`        | Model used for chat                                               |
| `EMBED_MODEL`       | `nomic-embed-text`     | Model used for embeddings                                         |
| `EMBED_DIM`         | `768`                  | Embedding size. Must match `vector(N)` in `db/init.sql`           |
| `VECTOR_STORE`      | `postgres`             | Vector store backend                                              |
| `POSTGRES_HOST`     | `localhost`            | Postgres host                                                     |
| `POSTGRES_PORT`     | `5432`                 | Postgres port                                                     |
| `POSTGRES_USER`     | `pyrag`                | Postgres user                                                     |
| `POSTGRES_PASSWORD` | `pyrag`                | Postgres password                                                 |
| `POSTGRES_DB`       | `pyrag`                | Postgres database                                                 |
| `DOCUMENTS_DIR`     | `./documents`          | Folder scanned by `pyrag scan`                                    |
| `PROCESSED_DIR`     | `./documents/processed`| Folder for processed documents                                    |
| `CHUNK_SIZE`        | `1000`                 | Max characters per chunk                                          |
| `CHUNK_OVERLAP`     | `150`                  | Characters of overlap when a long paragraph is split              |

Without `OPENAI_BASE_URL`, requests go to the real OpenAI API.

## Usage

```powershell
uv run pyrag chat            # interactive chat
uv run pyrag ingest <file>   # ingest one .txt / .md file
uv run pyrag scan            # ingest everything in DOCUMENTS_DIR
```

Ingestion is idempotent: a file whose content hash is unchanged is skipped,
and a changed file replaces its previous chunks.

Chat commands: `/reset` clears the conversation history, `/exit` (or `/quit`) leaves.

## Database

```powershell
docker compose up -d postgres   # start
docker compose down             # stop, keep data
docker compose down -v          # stop and wipe data (re-runs db/init.sql)
```

## Project layout

```
src/pyrag/
  cli.py        Typer CLI: chat, ingest, scan
  config.py     Environment-based configuration
  llm.py        Streaming chat client (OpenAI SDK)
  embeddings.py Embedding client
  chunking.py   Paragraph-aware text chunking
  ingest.py     File -> chunks -> embeddings -> store
  query.py      Question -> embedding -> top-k similar chunks
  stores/       VectorStore interface and Postgres implementation
db/init.sql     Postgres schema (documents, chunks, indexes)
docker-compose.yml
documents/      Source documents to ingest
```
