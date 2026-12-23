from watchdog.events import FileMovedEvent

from pyrag.ingest import _DebouncedHandler


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_text_file_is_stored_and_moved_to_processed(ingestor, cfg, store):
    path = write(cfg.documents_dir / "kraken.md", "The kraken lives in the sea.")
    ingestor.ingest_file(path)

    (doc,) = store.documents.values()
    assert doc["metadata"] == {"suffix": ".md", "kind": "text"}
    assert doc["chunks"][0].metadata == {"type": "text"}
    assert not path.exists()
    assert (cfg.processed_dir / "kraken.md").exists()


def test_unchanged_file_is_not_embedded_again(ingestor, cfg, embedder, monkeypatch):
    path = write(cfg.documents_dir / "a.txt", "same text")
    ingestor.ingest_file(path)

    monkeypatch.setattr(embedder, "embed", lambda texts: 1 / 0)
    ingestor.ingest_file(write(path, "same text"))


def test_changed_file_replaces_old_content_and_keeps_the_plain_name(
    ingestor, cfg, store
):
    path = cfg.documents_dir / "a.txt"
    ingestor.ingest_file(write(path, "version one"))
    ingestor.ingest_file(write(path, "version two"))

    assert store.texts() == "version two"
    assert (cfg.processed_dir / "a.txt").read_text() == "version two"
    (older,) = cfg.processed_dir.glob("a.*.txt")
    assert older.read_text() == "version one"


def test_unsupported_file_is_left_alone(ingestor, cfg, store):
    path = write(cfg.documents_dir / "notes.pdf", "nope")
    ingestor.ingest_file(path)
    assert store.documents == {}
    assert path.exists()


def test_text_from_outside_the_documents_folder_is_not_moved(
    ingestor, cfg, tmp_path
):
    path = write(tmp_path / "elsewhere" / "mine.txt", "keep me here")
    ingestor.ingest_file(path)
    assert path.exists()
    assert not (cfg.processed_dir / "mine.txt").exists()


def test_image_is_described_and_stored(ingestor, cfg, store, chat):
    path = write(cfg.documents_dir / "kraken.jpg", "fake image bytes")
    ingestor.ingest_file(path)

    assert chat.described == ["kraken.jpg"]
    assert store.texts() == "[Image: kraken.jpg]\na drawing of a kraken"
    (doc,) = store.documents.values()
    assert doc["metadata"]["kind"] == "image"
    assert doc["chunks"][0].metadata == {"type": "image"}


def test_given_description_skips_the_vision_model(ingestor, cfg, store, chat):
    path = write(cfg.documents_dir / "kraken.jpg", "fake image bytes")
    ingestor.ingest_file(path, description="my own words")
    assert chat.described == []
    assert "my own words" in store.texts()


def test_image_from_outside_is_copied_so_the_web_ui_can_show_it(
    ingestor, cfg, tmp_path
):
    path = write(tmp_path / "elsewhere" / "nessie.png", "fake image bytes")
    ingestor.ingest_file(path)
    assert path.exists()
    assert (cfg.processed_dir / "nessie.png").exists()


def test_renaming_a_file_into_the_folder_schedules_the_new_name(
    ingestor, monkeypatch
):
    handler = _DebouncedHandler(ingestor)
    scheduled = []
    monkeypatch.setattr(handler, "_schedule", scheduled.append)
    handler.on_moved(FileMovedEvent("download.tmp", "download.txt"))
    assert scheduled == ["download.txt"]
