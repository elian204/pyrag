from __future__ import annotations

import hashlib
import logging
import shutil
import threading
import time
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .chunking import chunk_text
from .config import Config
from .embeddings import Embedder
from .llm import ChatClient
from .stores.base import StoredChunk, VectorStore

log = logging.getLogger(__name__)

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | IMAGE_SUFFIXES

IMAGE_DESCRIBE_PROMPT = (
    "Describe this image in detail for a search index. Include the main "
    "subject, any creatures, people, or objects present, the setting, "
    "mood, colours, and any distinctive visual features. Be factual and "
    "concise -- a short paragraph is enough. Do not editorialise."
)


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_under(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


class Ingestor:
    def __init__(
        self,
        config: Config,
        store: VectorStore,
        embedder: Embedder,
        chat: ChatClient | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.embedder = embedder
        self.chat = chat

    def ingest_file(
        self, path: Path, description: str | None = None, force: bool = False
    ) -> None:
        """Ingest one file. `force` re-ingests even if the content is unchanged."""
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            log.info("Skipping unsupported file: %s", path.name)
            return

        try:
            data = path.read_bytes()
        except FileNotFoundError:
            log.warning("File vanished before read: %s", path)
            return

        content_hash = _hash_bytes(data)
        source_path = str(path.resolve())

        if not force and self.store.has_document(source_path, content_hash):
            log.info("Unchanged, skipping embed: %s", path.name)
            self._move_to_processed(path)
            return

        if suffix in IMAGE_SUFFIXES:
            self._ingest_image(path, source_path, content_hash, description)
        else:
            self._ingest_text(path, data, source_path, content_hash)

    def _ingest_text(
        self, path: Path, data: bytes, source_path: str, content_hash: str
    ) -> None:
        text = data.decode("utf-8", errors="replace")
        chunks = chunk_text(text, self.config.chunk_size, self.config.chunk_overlap)
        if not chunks:
            log.warning("No content to ingest in %s", path.name)
            self._move_to_processed(path)
            return

        log.info("Embedding %d chunks from %s", len(chunks), path.name)
        embeddings = self.embedder.embed([c.text for c in chunks])

        stored = [
            StoredChunk(
                index=c.index,
                text=c.text,
                embedding=emb,
                metadata={"type": "text"},
            )
            for c, emb in zip(chunks, embeddings, strict=True)
        ]

        self.store.upsert_document(
            source_path,
            content_hash,
            stored,
            metadata={"suffix": path.suffix.lower(), "kind": "text"},
        )
        log.info("Ingested %s (%d chunks)", path.name, len(stored))
        self._move_to_processed(path)

    def _ingest_image(
        self,
        path: Path,
        source_path: str,
        content_hash: str,
        description: str | None,
    ) -> None:
        if description is None:
            if self.chat is None:
                raise RuntimeError(
                    "Image ingestion requires a ChatClient or an explicit "
                    "description; construct the Ingestor with chat=ChatClient(...)"
                )
            log.info(
                "Describing image %s with %s...", path.name, self.config.vision_model
            )
            description = self.chat.describe(
                self.config.vision_model, IMAGE_DESCRIBE_PROMPT, path
            )
        description = description.strip()
        if not description:
            log.warning("Empty description for %s; falling back to filename", path.name)
            description = f"Image file: {path.name}"

        chunk_body = f"[Image: {path.name}]\n{description}"
        [embedding] = self.embedder.embed([chunk_body])

        self.store.upsert_document(
            source_path,
            content_hash,
            [
                StoredChunk(
                    index=0,
                    text=chunk_body,
                    embedding=embedding,
                    metadata={"type": "image"},
                )
            ],
            metadata={"suffix": path.suffix.lower(), "kind": "image"},
        )
        log.info("Ingested image %s", path.name)
        self._move_to_processed(path)

    def _move_to_processed(self, path: Path) -> None:
        # Only files dropped into the documents folder are moved. A file ingested
        # from elsewhere (e.g. `pyrag ingest ~/notes.txt`) must stay where it is,
        # and files already in the processed folder must not be moved again.
        processed = self.config.processed_dir
        if _is_under(path, processed):
            return
        inside_inbox = _is_under(path, self.config.documents_dir)
        is_image = path.suffix.lower() in IMAGE_SUFFIXES
        if not inside_inbox and not is_image:
            return
        processed.mkdir(parents=True, exist_ok=True)
        target = processed / path.name
        # The newest version always keeps the plain name, because the web UI
        # serves images as /files/<name>. An older copy is renamed aside.
        if target.exists():
            ts = time.strftime("%Y%m%d-%H%M%S")
            target.replace(processed / f"{path.stem}.{ts}{path.suffix}")
        if inside_inbox:
            shutil.move(str(path), str(target))
            log.info("Moved -> %s", target)
        else:
            # Images ingested from elsewhere are copied so the web UI can show them.
            shutil.copy2(path, target)
            log.info("Copied -> %s", target)


class _DebouncedHandler(FileSystemEventHandler):
    def __init__(self, ingestor: Ingestor, debounce_seconds: float = 0.75) -> None:
        self._ingestor = ingestor
        self._debounce = debounce_seconds
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()
        self._ingest_lock = threading.Lock()
        self._processed_dir = ingestor.config.processed_dir

    def _schedule(self, raw_path: str) -> None:
        path = Path(raw_path)
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            return

        if _is_under(path, self._processed_dir):
            return

        with self._lock:
            existing = self._timers.pop(raw_path, None)
            if existing is not None:
                existing.cancel()
            timer = threading.Timer(self._debounce, self._fire, args=(raw_path,))
            timer.daemon = True
            self._timers[raw_path] = timer
            timer.start()

    def _fire(self, raw_path: str) -> None:
        with self._lock:
            self._timers.pop(raw_path, None)

        path = Path(raw_path)
        if not path.exists():
            return

        # Debounce timers fire on separate threads, but they all share one
        # database connection; ingest one file at a time so transactions
        # from different files can't interleave.
        with self._ingest_lock:
            try:
                self._ingestor.ingest_file(path)
            except Exception:
                log.exception("Failed to ingest %s", path)

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule(str(event.src_path))

    def on_moved(self, event: FileSystemEvent) -> None:
        # For a rename/move, the file now lives at dest_path (src_path is gone).
        if not event.is_directory:
            self._schedule(str(event.dest_path))

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._schedule(str(event.src_path))


def initial_scan(ingestor: Ingestor) -> None:
    docs = ingestor.config.documents_dir
    processed = ingestor.config.processed_dir
    for path in sorted(docs.iterdir()):
        if path.is_dir():
            continue
        if _is_under(path, processed):
            continue
        try:
            ingestor.ingest_file(path)
        except Exception:
            log.exception("Failed to ingest %s during initial scan", path)


def watch(ingestor: Ingestor) -> None:
    ingestor.config.ensure_dirs()
    docs = ingestor.config.documents_dir

    log.info("Initial scan of %s", docs)
    initial_scan(ingestor)

    handler = _DebouncedHandler(ingestor)
    observer = Observer()
    observer.schedule(handler, str(docs), recursive=False)
    observer.start()
    log.info("Watching %s (Ctrl-C to stop)", docs)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Stopping watcher...")
    finally:
        observer.stop()
        observer.join()
