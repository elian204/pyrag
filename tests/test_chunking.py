import pytest

from pyrag.chunking import chunk_text


def test_short_paragraphs_are_packed_into_one_chunk():
    chunks = chunk_text("one\n\ntwo\n\nthree", chunk_size=100, overlap=10)
    assert [c.text for c in chunks] == ["one\n\ntwo\n\nthree"]


def test_paragraphs_that_do_not_fit_start_a_new_chunk():
    chunks = chunk_text("a" * 60 + "\n\n" + "b" * 60, chunk_size=100, overlap=10)
    assert [c.text for c in chunks] == ["a" * 60, "b" * 60]
    assert [c.index for c in chunks] == [0, 1]


def test_long_paragraph_is_split_with_overlap():
    text = "".join(str(i % 10) for i in range(250))
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert all(len(c.text) <= 100 for c in chunks)
    assert chunks[0].text[-20:] == chunks[1].text[:20]
    assert chunks[-1].text.endswith(text[-10:])


@pytest.mark.timeout(5)  # the bug this guards against loops and eats memory
@pytest.mark.parametrize("overlap", [100, 150])
def test_overlap_must_be_smaller_than_chunk_size(overlap):
    # An overlap equal to the chunk size would never advance.
    with pytest.raises(ValueError):
        chunk_text("x" * 300, chunk_size=100, overlap=overlap)


def test_blank_text_gives_no_chunks():
    assert chunk_text("  \n\n  ", chunk_size=100, overlap=10) == []
