from pathlib import Path
from typing import List

from app.infra.llm_client import LLMClient
from app.infra.pdf_generator import PDFGenerator
from app.infra.pdf_parser import PDFParser


class TranslationService:
    """PDF → 번역 → PDF 최소 파이프라인 서비스."""

    def __init__(self, max_chars_per_chunk: int = 3000) -> None:
        if max_chars_per_chunk < 1:
            raise ValueError("max_chars_per_chunk must be positive")
        self._parser = PDFParser()
        self._llm = LLMClient()
        self._generator = PDFGenerator()
        self._max_chars_per_chunk = max_chars_per_chunk

    def translate_pdf(self, input_pdf: Path | str, output_pdf: Path | str) -> None:
        """PDF를 읽어 간단히 페이지 단위 텍스트로 추출 → LLM 번역 → 새 PDF 생성."""

        pages = self._parser.extract_pages(input_pdf)
        if not pages:
            # 빈 문서라도 최소한 빈 PDF는 생성
            self._generator.generate([""], output_pdf)
            return

        joined = "\n\n".join(pages)
        chunks = self._split_into_chunks(joined)

        translated_chunks: List[str] = []
        for chunk in chunks:
            # 경계의 공백은 번역하지 않고 원문 그대로 복원한다.
            if chunk.isspace():
                translated_chunks.append(chunk)
            else:
                translated_chunks.append(self._llm.translate_chunk(chunk))

        translated_text = "".join(translated_chunks)
        translated_paragraphs = translated_text.split("\n\n")

        self._generator.generate(translated_paragraphs, output_pdf)

    def get_page_count(self, input_pdf: Path | str) -> int:
        """PDF 페이지 수를 반환하는 헬퍼.

        메타데이터(page_count) 저장용으로 사용된다.
        """

        pages = self._parser.extract_pages(input_pdf)
        return len(pages)

    def _split_into_chunks(self, text: str) -> List[str]:
        chunks: List[str] = []
        start = 0
        while start < len(text):
            limit = min(start + self._max_chars_per_chunk, len(text))
            if text[start].isspace():
                end = start + 1
                while end < limit and text[end].isspace():
                    end += 1
            else:
                end = limit
                # 문단, 줄, 단어 순으로 경계를 찾고 긴 단어만 글자 수로 자른다.
                if end < len(text) and not text[end].isspace():
                    for separator in ("\n\n", "\n", " "):
                        boundary = text.rfind(separator, start + 1, end)
                        if boundary != -1:
                            end = boundary
                            break
                while text[end - 1].isspace():
                    end -= 1
            chunks.append(text[start:end])
            start = end
        return chunks
