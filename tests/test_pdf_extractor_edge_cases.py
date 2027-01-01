"""Defensive edge-case tests for scientific PDF extraction."""

from unittest.mock import MagicMock

import pymupdf
import pytest

from src.ingestion.exceptions import TextExtractionError
from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.validator import DocumentValidator


@pytest.fixture
def validated_document(tmp_path):
    """Generate and validate a scientific PDF."""

    path = tmp_path / "scientific_research.pdf"

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Scientific research content.",
        )

        document.save(str(path))

    validator = DocumentValidator()

    return validator.validate(path)


def test_extraction_requires_authentication(
    validated_document,
    monkeypatch,
):
    """Reject a PDF requiring authentication during extraction."""

    mock_document = MagicMock()

    mock_document.needs_pass = True
    mock_document.page_count = validated_document.total_pages

    mock_document.__enter__.return_value = mock_document
    mock_document.__exit__.return_value = False

    monkeypatch.setattr(
        pymupdf,
        "open",
        lambda *args, **kwargs: mock_document,
    )

    extractor = PDFExtractor()

    with pytest.raises(
        TextExtractionError,
        match="PDF requires authentication",
    ) as exc_info:
        extractor.extract(validated_document)

    assert (
        exc_info.value.document_id
        == validated_document.document_id
    )

    assert (
        exc_info.value.error_code
        == "TEXT_EXTRACTION_ERROR"
    )

    mock_document.__iter__.assert_not_called()
