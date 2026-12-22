# pyrag

A small local RAG (retrieval-augmented generation) application in Python.
It talks to any OpenAI-compatible API, and is set up for a local
[Ollama](https://ollama.com) server by default. Documents are chunked,
embedded, and stored in Postgres with [pgvector](https://github.com/pgvector/pgvector).

**Status:** early stage. Document ingestion, vector retrieval and retrieval-augmented
chat (with sources) work. Retrieval is hybrid (vector similarity + Postgres full-text
search, merged with Reciprocal Rank Fusion); there is no score cutoff or re-ranking yet.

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
| `VECTOR_STORE`      | `postgres`             | Vector store backend: `postgres` or `weaviate`                    |
| `WEAVIATE_HOST`     | `localhost`            | Weaviate host (when `VECTOR_STORE=weaviate`)                      |
| `WEAVIATE_HTTP_PORT`| `8080`                 | Weaviate HTTP port                                                |
| `WEAVIATE_GRPC_PORT`| `50051`                | Weaviate gRPC port                                                |
| `WEAVIATE_COLLECTION`| `PyRagChunk`          | Weaviate collection name                                          |
| `POSTGRES_HOST`     | `localhost`            | Postgres host                                                     |
| `POSTGRES_PORT`     | `5432`                 | Postgres port                                                     |
| `POSTGRES_USER`     | `pyrag`                | Postgres user                                                     |
| `POSTGRES_PASSWORD` | `pyrag`                | Postgres password                                                 |
| `POSTGRES_DB`       | `pyrag`                | Postgres database                                                 |
| `DOCUMENTS_DIR`     | `./documents`          | Folder scanned by `pyrag scan`                                    |
| `PROCESSED_DIR`     | `./documents/processed`| Folder for processed documents                                    |
| `CHUNK_SIZE`        | `1000`                 | Max characters per chunk                                          |
| `CHUNK_OVERLAP`     | `150`                  | Characters of overlap when a long paragraph is split              |
| `TOP_K`             | `5`                    | Number of chunks retrieved per question                           |
| `SYSTEM_PROMPT_FILE`| _(built-in prompt)_    | Path to a text file with the system prompt, e.g. `./prompts/system-prompt.txt` |

Without `OPENAI_BASE_URL`, requests go to the real OpenAI API.

## Usage

```powershell
uv run pyrag chat            # interactive chat, answers use retrieved documents
uv run pyrag serve           # web UI at http://127.0.0.1:8000 (chat + document upload)
uv run pyrag ask "question"  # one-shot question (add --k N to override TOP_K)
uv run pyrag ingest <file>   # ingest one .txt / .md file
uv run pyrag scan            # ingest everything in DOCUMENTS_DIR
uv run pyrag watch           # ingest DOCUMENTS_DIR, then keep watching for new/changed files
```

Ingestion is idempotent: a file whose content hash is unchanged is skipped,
and a changed file replaces its previous chunks.

Files ingested from inside `DOCUMENTS_DIR` (by `scan` or `watch`) are moved to
`PROCESSED_DIR` afterwards, so the documents folder works like an inbox. Files
ingested from elsewhere with `pyrag ingest <file>` are left where they are.

Chat commands: `/reset` clears the conversation history, `/exit` (or `/quit`) leaves.

Follow-up questions (in `chat` and the web UI) are first rewritten by the chat model
into a standalone search query, so "Where does it live?" searches for the thing you
were talking about. This adds one extra model call per follow-up.

### Web UI

`pyrag serve` starts a FastAPI server (`--host`, `--port`, `--reload` are available).
The page streams answers with their sources, and the document button uploads a
`.txt` / `.md` file, which is ingested immediately. The server binds to
`127.0.0.1` by default and has no authentication, so don't expose it to a network
as-is. The page loads Tailwind, `marked` and DOMPurify from CDNs, so it needs
internet access in the browser. The image-upload button is a placeholder: its
backend endpoints are not implemented yet.

## Database

```powershell
docker compose up -d postgres   # start
docker compose down             # stop, keep data
docker compose down -v          # stop and wipe data (re-runs db/init.sql)
```

Weaviate is an optional alternative backend. Start it and select it in `.env`:

```powershell
docker compose --profile weaviate up -d weaviate
# .env: VECTOR_STORE=weaviate
```

Each backend keeps its own data, so documents must be ingested again after
switching.

## Project layout

```
src/pyrag/
  cli.py        Typer CLI: chat, ask, ingest, scan, watch, serve
  web.py        FastAPI app: /api/chat (SSE), /api/upload
  static/       Single-page web UI (index.html)
  config.py     Environment-based configuration
  llm.py        Streaming chat client (OpenAI SDK)
  embeddings.py Embedding client
  chunking.py   Paragraph-aware text chunking
  ingest.py     File -> chunks -> embeddings -> store; folder watcher
  query.py      Query rewriting, retrieval and prompt building
  stores/       VectorStore interface; Postgres and Weaviate implementations
db/init.sql     Postgres schema (documents, chunks, indexes)
docker-compose.yml
documents/      Source documents to ingest
prompts/        System prompt text
```
