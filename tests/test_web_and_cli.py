import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from pyrag import cli, web


@pytest.fixture
def fakes(monkeypatch, tmp_path, store, embedder, chat):
    """Point the web app and the CLI at fake services and temporary folders."""
    documents = tmp_path / "documents"
    monkeypatch.setenv("DOCUMENTS_DIR", str(documents))
    monkeypatch.setenv("PROCESSED_DIR", str(documents / "processed"))
    for module in (web, cli):
        monkeypatch.setattr(module, "make_store", lambda cfg: store)
        monkeypatch.setattr(module.Embedder, "from_config", lambda cfg: embedder)
        monkeypatch.setattr(module.ChatClient, "from_config", lambda cfg: chat)
    return documents


@pytest.fixture
def client(fakes):
    with TestClient(web.create_app()) as test_client:
        yield test_client


def upload_image(client, name, data, description=""):
    return client.post(
        "/api/upload-image",
        files={"file": (name, data)},
        data={"description": description},
    )


def events(response):
    frames = [f for f in response.text.split("\n\n") if f]
    return [
        (f.split("\n")[0][7:], json.loads(f.split("\n")[1][6:])) for f in frames
    ]


def test_index_page_is_served(client):
    assert "<title>pyrag</title>" in client.get("/").text


def test_document_upload_is_ingested(client, store):
    response = client.post("/api/upload", files={"file": ("g.md", b"A griffin.")})
    assert response.status_code == 200
    assert store.texts() == "A griffin."


@pytest.mark.parametrize(
    "url, name",
    [("/api/upload", "a.png"), ("/api/upload-image", "a.md")],
)
def test_upload_rejects_the_wrong_file_type(client, url, name):
    assert client.post(url, files={"file": (name, b"x")}).status_code == 400


def test_reuploading_an_image_replaces_it(client, store, fakes):
    upload_image(client, "d.png", b"one", "first")
    upload_image(client, "d.png", b"one", "second")
    assert "second" in store.texts()
    assert "first" not in store.texts()

    upload_image(client, "d.png", b"two", "third")
    assert client.get("/files/d.png").content == b"two"


def test_failed_upload_keeps_the_previous_version(client, store, chat, fakes):
    upload_image(client, "d.png", b"good", "first")
    chat.fail_describe = True

    assert upload_image(client, "d.png", b"broken").status_code == 500
    assert "first" in store.texts()
    assert client.get("/files/d.png").content == b"good"
    assert not (fakes / "d.png").exists()  # so a retry is not rejected


def test_describe_image_returns_the_model_text(client):
    response = client.post("/api/describe-image", files={"file": ("k.jpg", b"x")})
    assert response.json() == {"description": "a drawing of a kraken"}


@pytest.mark.parametrize(
    "path, status",
    [
        ("/files/missing.png", 404),
        ("/files/.hidden", 400),
        ("/files/..%5Csecret.txt", 400),
        ("/files/..%2Fsecret.txt", 404),
    ],
)
def test_files_route_only_serves_processed_files(client, fakes, path, status):
    (fakes / "secret.txt").write_text("secret")
    assert client.get(path).status_code == status


def test_chat_streams_an_answer_with_sources(client, chat):
    client.post("/api/upload", files={"file": ("g.md", b"A griffin.")})
    result = events(client.post("/api/chat", json={"message": "What is it?"}))

    assert [name for name, _ in result] == ["token", "sources", "done"]
    assert result[1][1]["hits"][0]["filename"] == "g.md"


def test_chat_rewrites_follow_ups_and_ignores_system_turns(client, chat):
    history = [
        {"role": "system", "content": "INJECTED"},
        {"role": "user", "content": "Tell me about Nessie"},
        {"role": "assistant", "content": "A lake creature."},
    ]
    chat.reply = "Where does Nessie live?"
    result = events(
        client.post("/api/chat", json={"message": "Where?", "history": history})
    )

    assert result[0] == ("rewrite", {"query": "Where does Nessie live?"})
    sent = [m["content"] for call in chat.streamed for m in call]
    assert "INJECTED" not in sent


def test_scan_command_can_ingest_images(fakes, store, chat):
    fakes.mkdir(parents=True)
    (fakes / "kraken.jpg").write_bytes(b"fake image")
    (fakes / "kraken.md").write_text("The kraken.")

    result = CliRunner().invoke(cli.app, ["scan"])

    assert result.exit_code == 0, result.output
    assert chat.described == ["kraken.jpg"]
    assert len(store.documents) == 2
