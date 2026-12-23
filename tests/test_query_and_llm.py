from types import SimpleNamespace

from PIL import Image

from pyrag.llm import ChatClient
from pyrag.query import (
    RetrievedContext,
    build_user_message,
    initial_messages,
    retrieve,
    rewrite_query,
)
from pyrag.stores.base import SearchHit, StoredChunk


def test_retrieve_embeds_the_question_as_a_list(store, embedder):
    store.upsert_document("a.txt", "h", [StoredChunk(0, "text", [1.0], {})])
    ctx = retrieve(store, embedder, "question?", k=3)
    assert [h.text for h in ctx.hits] == ["text"]


def test_image_hits_get_a_url_and_a_reminder():
    hit = SearchHit("docs/sea monster (1).png", 0, "desc", 0.8, {"type": "image"})
    message = build_user_message("show me", RetrievedContext([hit]))
    assert "Image URL: /files/sea%20monster%20%281%29.png" in message
    assert "Reminder:" in message


def test_text_hits_get_no_image_url():
    hit = SearchHit("a.txt", 0, "desc", 0.8, {"type": "text"})
    message = build_user_message("tell me", RetrievedContext([hit]))
    assert "Image URL" not in message
    assert "Reminder:" not in message


def test_system_prompt_is_followed_by_the_image_rules():
    (system,) = initial_messages("Be brief.")
    assert system["role"] == "system"
    assert system["content"].startswith("Be brief.\n\n")
    assert "IMAGES:" in system["content"]


def test_first_question_is_not_rewritten(chat):
    assert rewrite_query(chat, [], "Where is it?") == "Where is it?"
    assert chat.streamed == []


def test_follow_up_is_rewritten_and_quotes_are_stripped(chat):
    chat.reply = '"Where does Nessie live?"'
    history = [{"role": "user", "content": "Tell me about Nessie"}]
    assert rewrite_query(chat, history, "Where?") == "Where does Nessie live?"


def test_empty_rewrite_falls_back_to_the_question(chat):
    chat.reply = "   "
    history = [{"role": "user", "content": "hi"}]
    assert rewrite_query(chat, history, "Where?") == "Where?"


def test_describe_converts_webp_to_png(tmp_path):
    path = tmp_path / "unicorn.webp"
    Image.new("RGB", (4, 4), "white").save(path)
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        message = SimpleNamespace(content="  a unicorn  ")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = ChatClient(base_url="http://127.0.0.1:9/v1", api_key="x", model="m")
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    assert client.describe("vision", "describe", path) == "a unicorn"
    url = sent["messages"][0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
