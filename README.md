# pyrag

A small local RAG (retrieval-augmented generation) application in Python.
It talks to any OpenAI-compatible API, and is set up for a local
[Ollama](https://ollama.com) server by default. Documents are chunked,
embedded, and stored in Postgres with [pgvector](https://github.com/pgvector/pgvector).

**Features:** text and image ingestion, hybrid retrieval (vector similarity +
keyword search, merged with Reciprocal Rank Fusion), retrieval-augmented chat with
sources in the terminal and in a web UI, and a folder watcher.

**Not included:** score cutoff, re-ranking, authentication.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- [Docker](https://www.docker.com/) (for Postgres + pgvector)
- A running Ollama server with the models pulled:
  ```powershell
  ollama pull qwen3:4b
  ollama pull nomic-embed-text
  ollama pull llava:7b          # only needed for images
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
| `VISION_MODEL`      | `llava:7b`             | Model that describes images during ingestion                      |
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
uv run pyrag serve           # web UI at http://127.0.0.1:8000 (chat + uploads)
uv run pyrag ask "question"  # one-shot question (add --k N to override TOP_K)
uv run pyrag ingest <file>   # ingest one text or image file
uv run pyrag scan            # ingest everything in DOCUMENTS_DIR
uv run pyrag watch           # ingest DOCUMENTS_DIR, then keep watching for new/changed files
```

Ingestion is idempotent: a file whose content hash is unchanged is skipped,
and a changed file replaces its previous chunks.

Files ingested from inside `DOCUMENTS_DIR` (by `scan` or `watch`) are moved to
`PROCESSED_DIR` afterwards, so the documents folder works like an inbox. Files
ingested from elsewhere with `pyrag ingest <file>` are left where they are (images
are also copied into `PROCESSED_DIR` so the web UI can show them). The newest
version of a file keeps its name there; older copies get a timestamp.

### Images

Supported: `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.bmp`. The vision model writes
a text description of each image, and that description is what gets embedded and
searched. Small vision models make mistakes, so for important images write your own
description in the web UI. Answers in the web UI can show matching images inline;
the terminal shows them as markdown links.

Chat commands: `/reset` clears the conversation history, `/exit` (or `/quit`) leaves.

Follow-up questions (in `chat` and the web UI) are first rewritten by the chat model
into a standalone search query, so "Where does it live?" searches for the thing you
were talking about. This adds one extra model call per follow-up.

### Web UI

`pyrag serve` starts a FastAPI server (`--host`, `--port`, `--reload` are available).
The page streams answers with their sources. The document button uploads a `.txt` /
`.md` file; the image button uploads an image with a description you write or
generate. Uploads are ingested immediately, and re-uploading a name replaces it.
The server binds to `127.0.0.1` by default and has no authentication, so don't
expose it to a network as-is. The page loads Tailwind, `marked` and DOMPurify from
CDNs, so it needs internet access in the browser. Don't run `pyrag watch` on the
same folder at the same time as uploading, or both will ingest the upload.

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

## Tests

```powershell
uv run pytest        # add -rs to see why anything was skipped
```

Most tests use fake models and an in-memory store, so they need neither Ollama nor
Docker. The `integration` tests run against real Postgres and Weaviate and are
skipped when those are not running. They use a separate `pyrag_test` database and
`PyRagTest` collection, so ingested documents are not touched.

```powershell
docker compose --profile weaviate up -d   # start both databases
uv run pytest
```

## Project layout

```
src/pyrag/
  cli.py        Typer CLI: chat, ask, ingest, scan, watch, serve
  web.py        FastAPI app: chat (SSE), uploads, image description, /files
  static/       Single-page web UI (index.html)
  config.py     Environment-based configuration
  llm.py        Chat and vision client (OpenAI SDK)
  embeddings.py Embedding client
  chunking.py   Paragraph-aware text chunking
  ingest.py     File -> chunks -> embeddings -> store; folder watcher
  query.py      Query rewriting, retrieval and prompt building
  stores/       VectorStore interface; Postgres and Weaviate implementations
tests/          Unit, web/CLI and database integration tests
db/init.sql     Postgres schema (documents, chunks, indexes)
docker-compose.yml
documents/      Source documents to ingest
prompts/        System prompt text
```
