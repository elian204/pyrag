# pyrag

A small local RAG (retrieval-augmented generation) application in Python.
It talks to any OpenAI-compatible API, and is set up for a local
[Ollama](https://ollama.com) server by default.

**Status:** early stage. Only the streaming chat CLI exists so far; document
ingestion and retrieval are not implemented yet.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- A running Ollama server with a chat model pulled, e.g. `ollama pull qwen3:4b`

## Setup

```powershell
uv sync
```

Create a `.env` file in the project root (it is gitignored):

```
OPENAI_BASE_URL=http://localhost:11434/v1
CHAT_MODEL=qwen3:4b
```

| Variable          | Default         | Description                                                      |
| ----------------- | --------------- | ---------------------------------------------------------------- |
| `OPENAI_BASE_URL` | _(OpenAI API)_  | Base URL of an OpenAI-compatible server. Set it for Ollama.      |
| `OPENAI_API_KEY`  | `unused-local`  | API key. Not needed for Ollama; required for the real OpenAI API |
| `CHAT_MODEL`      | `gemma3:latest` | Model name used for chat                                         |

Without `OPENAI_BASE_URL`, requests go to the real OpenAI API.

## Usage

```powershell
uv run pyrag
```

Chat commands: `/reset` clears the conversation history, `/exit` (or `/quit`) leaves.

## Project layout

```
src/pyrag/
  cli.py      Typer CLI and chat loop
  config.py   Environment-based configuration
  llm.py      Streaming chat client (OpenAI SDK)
```
