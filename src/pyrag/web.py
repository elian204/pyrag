from __future__ import annotations

import json
import logging
import mimetypes
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .config import load_config
from .embeddings import Embedder
from .ingest import IMAGE_DESCRIBE_PROMPT, IMAGE_SUFFIXES, TEXT_SUFFIXES, Ingestor
from .llm import ChatClient, Message
from .query import build_user_message, initial_messages, retrieve, rewrite_query
from .stores.factory import make_store

log = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent / "static"

# Not every OS maps .webp, which would serve it as a generic download.
mimetypes.add_type("image/webp", ".webp")


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatTurn] = []
    k: int | None = None


def create_app() -> FastAPI:
    cfg = load_config()
    cfg.ensure_dirs()

    store = make_store(cfg)
    embedder = Embedder.from_config(cfg)
    chat = ChatClient.from_config(cfg)
    ingestor = Ingestor(cfg, store, embedder, chat=chat)
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            store.close()

    app = FastAPI(title="pyrag", lifespan=lifespan)
    app.state.cfg = cfg
    app.state.store = store
    app.state.embedder = embedder
    app.state.chat = chat
    app.state.ingestor = ingestor
    app.state.lock = lock

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")
    
    @app.get("/files/{filename}")
    def serve_file(filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or filename.startswith("."):
            raise HTTPException(status_code=400, detail="invalid filename")
        processed = cfg.processed_dir.resolve()
        target = (processed / filename).resolve()
        if not target.is_relative_to(processed):
            raise HTTPException(status_code=400, detail="invalid path")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(target)

    @app.post("/api/chat")
    def chat_endpoint(req: ChatRequest) -> StreamingResponse:
        question = req.message.strip()
        if not question:
            raise HTTPException(status_code=400, detail="empty message")
        top_k = req.k if req.k is not None else cfg.top_k

        def event_stream():
            try:
                # Only accept user/assistant turns from the client, so a request
                # can't smuggle in its own "system" message.
                raw_history: list[Message] = [
                    {"role": t.role, "content": t.content}
                    for t in req.history
                    if t.role in ("user", "assistant")
                ]

                search_query = rewrite_query(chat, raw_history, question)
                if search_query != question:
                    yield _sse("rewrite", {"query": search_query})

                with lock:
                    ctx = retrieve(store, embedder, search_query, top_k)

                messages: list[Message] = initial_messages(cfg.system_prompt)
                messages.extend(raw_history)
                messages.append(
                    {"role":"user", "content": build_user_message(question, ctx)}
                )

                for piece in chat.stream(messages):
                    yield _sse("token", {"text":piece})

                yield _sse("sources", {"hits": _hits_payload(ctx.hits)})
                yield _sse("done", {})

            except Exception as exc:
                log.exception("chat endpoint failed")
                yield _sse("error", {"message": str(exc)})

        return StreamingResponse(event_stream(), media_type="text/event-stream")
    
    def handle_upload(
        file: UploadFile,
        allowed: set[str],
        label: str,
        description: str | None = None,
    ) -> dict[str, Any]:
        name = Path(file.filename or "").name
        if not name or name.startswith("."):
            raise HTTPException(status_code=400, detail="invalid filename")

        suffix = Path(name).suffix.lower()
        if suffix not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported {label} type: {suffix or 'no extension'}",
            )

        target = cfg.documents_dir / name
        if target.exists():
            raise HTTPException(
                status_code=409,
                detail=f"{name} already exists in documents",
            )

        data = file.file.read()
        target.write_bytes(data)

        with lock:
            try:
                # Re-uploading a name replaces it. The old version is only
                # overwritten once the new one has been ingested successfully.
                ingestor.ingest_file(target, description=description, force=True)
            except Exception as exc:
                log.exception("ingest failed for %s", target)
                # Don't leave the half-handled upload behind: otherwise a retry
                # would be rejected with "already exists".
                target.unlink(missing_ok=True)
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            
        return {"filename": name, "bytes": len(data)}

    @app.post("/api/upload")
    def upload(file: UploadFile) -> dict[str, Any]:
        return handle_upload(file, TEXT_SUFFIXES, "document")

    @app.post("/api/upload-image")
    def upload_image(
        file: UploadFile,
        description: str = Form(""),
    ) -> dict[str, Any]:
        text = description.strip() or None
        return handle_upload(file, IMAGE_SUFFIXES, "image", description=text)

    @app.post("/api/describe-image")
    def describe_image(file: UploadFile) -> dict[str, str]:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            raise HTTPException(status_code=400, detail="unsupported image type")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file.file.read())
            tmp_path = Path(tmp.name)
        try:
            description = chat.describe(
                cfg.vision_model, IMAGE_DESCRIBE_PROMPT, tmp_path
            )
        except Exception as exc:
            log.exception("describe failed for %s", file.filename)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)
        return {"description": description}

    return app



def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _hits_payload(hits: list) -> list[dict[str, Any]]:
    return [
        {
            "filename": Path(h.source_path).name,
            "chunk_index": h.chunk_index,
            "score": round(float(h.score), 3),
        }
        for h in hits
    ]


app = create_app()