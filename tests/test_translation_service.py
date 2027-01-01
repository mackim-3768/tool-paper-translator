from unittest.mock import Mock

import pytest

from app.services.translation_service import TranslationService


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr("app.services.translation_service.LLMClient", Mock)
    return TranslationService(max_chars_per_chunk=6)


@pytest.mark.parametrize(
    "text",
    [
        "ab\n\ncd",
        "abc\n\ndef",
        "abcdefghijklm",
        "one two three\n\n다음 문단",
        " \n\n\n\n\n\ntext\n\n",
        "😀" * 13,
    ],
)
def test_split_preserves_text_and_counts_separators(service, text):
    chunks = service._split_into_chunks(text)
    assert "".join(chunks) == text
    assert all(0 < len(chunk) <= 6 for chunk in chunks)


def test_long_paragraph_does_not_create_extra_paragraphs(service):
    service._parser.extract_pages = Mock(return_value=["one two three", "abcdEFGH"])
    service._llm.translate_chunk.side_effect = {
        "one": "하나", "two": "둘", "three": "셋", "abcdEF": "앞", "GH": "뒤"
    }.__getitem__
    service._generator.generate = Mock()

    service.translate_pdf("in.pdf", "out.pdf")

    service._generator.generate.assert_called_once_with(["하나 둘 셋", "앞뒤"], "out.pdf")


def test_short_paragraphs_still_share_one_request(service):
    service._parser.extract_pages = Mock(return_value=["ab", "cd"])
    service._llm.translate_chunk.return_value = "가\n\n나"
    service._generator.generate = Mock()

    service.translate_pdf("in.pdf", "out.pdf")

    service._llm.translate_chunk.assert_called_once_with("ab\n\ncd")
    service._generator.generate.assert_called_once_with(["가", "나"], "out.pdf")


def test_invalid_limit(service):
    with pytest.raises(ValueError):
        TranslationService(max_chars_per_chunk=0)


def test_failed_chunk_stops_without_replaying_or_writing_pdf(service):
    service._parser.extract_pages = Mock(return_value=["first", "second", "last"])
    service._llm.translate_chunk.side_effect = ["첫째", TimeoutError()]
    service._generator.generate = Mock()

    with pytest.raises(TimeoutError):
        service.translate_pdf("in.pdf", "out.pdf")

    assert [args[0] for args, _ in service._llm.translate_chunk.call_args_list] == [
        "first", "second"
    ]
    service._generator.generate.assert_not_called()
