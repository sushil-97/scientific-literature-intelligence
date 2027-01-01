"""Unit tests for scientific PDF text extraction."""

from pathlib import Path

import pymupdf
import pytest

from src.ingestion.exceptions import (
    DocumentAccessError,
    NoExtractableTextError,
    TextExtractionError,
)
from src.ingestion.models import DocumentPage
from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.validator import DocumentValidator


@pytest.fixture
def validator():
    """Create a document validator."""

    return DocumentValidator()


@pytest.fixture
def extractor():
    """Create a PDF text extractor."""

    return PDFExtractor()


@pytest.fixture
def scientific_pdf(tmp_path):
    """Generate a three-page scientific PDF."""

    path = tmp_path / "scientific_paper.pdf"

    contents = [
        "Introduction: Artificial intelligence in healthcare.",
        "Methods: The study evaluated 250 patients.",
        "Results: Accuracy was 95.2% with p < 0.05.",
    ]

    with pymupdf.open() as document:
        for content in contents:
            page = document.new_page()
            page.insert_text((72, 72), content)

        document.save(str(path))

    return path


@pytest.fixture
def partially_blank_pdf(tmp_path):
    """Generate a PDF containing an empty intermediate page."""

    path = tmp_path / "partially_blank.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "Scientific introduction.",
        )

        document.new_page()

        page = document.new_page()
        page.insert_text(
            (72, 72),
            "Scientific results.",
        )

        document.save(str(path))

    return path


@pytest.fixture
def blank_pdf(tmp_path):
    """Generate a PDF without extractable text."""

    path = tmp_path / "blank.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.new_page()
        document.save(str(path))

    return path


def test_successful_pdf_extraction(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert len(pages) == 3
    assert all(
        isinstance(page, DocumentPage)
        for page in pages
    )


def test_extracted_page_count(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert len(pages) == validated.total_pages


def test_page_number_preservation(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert [
        page.page_number for page in pages
    ] == [1, 2, 3]


def test_document_identity_preservation(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert all(
        page.document_id == validated.document_id
        for page in pages
    )


def test_extraction_method(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert all(
        page.extraction_method == "pymupdf"
        for page in pages
    )


@pytest.mark.parametrize(
    ("page_index", "expected_text"),
    [
        (0, "Artificial intelligence in healthcare."),
        (1, "The study evaluated 250 patients."),
        (2, "Accuracy was 95.2% with p < 0.05."),
    ],
)
def test_page_content_accuracy(
    validator,
    extractor,
    scientific_pdf,
    page_index,
    expected_text,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert expected_text in pages[page_index].text


@pytest.mark.parametrize(
    ("page_index", "scientific_value"),
    [
        (1, "250"),
        (2, "95.2%"),
        (2, "p < 0.05"),
    ],
)
def test_scientific_values_preserved(
    validator,
    extractor,
    scientific_pdf,
    page_index,
    scientific_value,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert scientific_value in pages[page_index].text


def test_page_content_is_not_mixed(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert "Introduction:" in pages[0].text
    assert "Methods:" not in pages[0].text

    assert "Methods:" in pages[1].text
    assert "Results:" not in pages[1].text

    assert "Results:" in pages[2].text
    assert "Introduction:" not in pages[2].text


def test_extracted_character_counts(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert all(
        page.character_count == len(page.text)
        for page in pages
    )

    assert all(
        page.character_count > 0
        for page in pages
    )


def test_extracted_word_counts(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    assert all(
        page.word_count == len(page.text.split())
        for page in pages
    )

    assert all(
        page.word_count > 0
        for page in pages
    )


def test_blank_page_preservation(
    validator,
    extractor,
    partially_blank_pdf,
):
    validated = validator.validate(partially_blank_pdf)
    pages = extractor.extract(validated)

    assert len(pages) == 3
    assert pages[0].is_empty is False
    assert pages[1].is_empty is True
    assert pages[2].is_empty is False


def test_blank_page_number_preservation(
    validator,
    extractor,
    partially_blank_pdf,
):
    validated = validator.validate(partially_blank_pdf)
    pages = extractor.extract(validated)

    assert pages[1].page_number == 2
    assert pages[2].page_number == 3


def test_document_without_extractable_text(
    validator,
    extractor,
    blank_pdf,
):
    validated = validator.validate(blank_pdf)

    with pytest.raises(NoExtractableTextError):
        extractor.extract(validated)


def test_no_extractable_text_error_identity(
    validator,
    extractor,
    blank_pdf,
):
    validated = validator.validate(blank_pdf)

    with pytest.raises(NoExtractableTextError) as exc_info:
        extractor.extract(validated)

    assert (
        exc_info.value.document_id
        == validated.document_id
    )

    assert (
        exc_info.value.error_code
        == "NO_EXTRACTABLE_TEXT"
    )


def test_document_modified_after_validation(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)

    with scientific_pdf.open("ab") as file:
        file.write(b"\nModified content")

    with pytest.raises(
        TextExtractionError,
        match="Document content changed after validation",
    ):
        extractor.extract(validated)


def test_same_size_content_modification(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)

    content = bytearray(scientific_pdf.read_bytes())

    content[0] ^= 1

    scientific_pdf.write_bytes(content)

    assert (
        scientific_pdf.stat().st_size
        == validated.file_size_bytes
    )

    with pytest.raises(
        TextExtractionError,
        match="Document content changed after validation",
    ):
        extractor.extract(validated)


def test_document_deleted_after_validation(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)

    scientific_pdf.unlink()

    with pytest.raises(DocumentAccessError):
        extractor.extract(validated)


def test_document_access_failure(
    validator,
    extractor,
    scientific_pdf,
    monkeypatch,
):
    validated = validator.validate(scientific_pdf)

    original_open = Path.open

    def blocked_open(self, *args, **kwargs):
        if self == scientific_pdf.resolve():
            raise PermissionError("Access denied")

        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", blocked_open)

    with pytest.raises(DocumentAccessError):
        extractor.extract(validated)


def test_page_count_mismatch(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)

    modified = validated.model_copy(
        update={
            "total_pages": validated.total_pages + 1
        }
    )

    with pytest.raises(
        TextExtractionError,
        match="PDF page count changed after validation",
    ):
        extractor.extract(modified)


def test_pdf_extraction_runtime_failure(
    validator,
    extractor,
    scientific_pdf,
    monkeypatch,
):
    validated = validator.validate(scientific_pdf)

    def failed_open(*args, **kwargs):
        raise RuntimeError("Simulated PDF parsing failure")

    monkeypatch.setattr(
        pymupdf,
        "open",
        failed_open,
    )

    with pytest.raises(
        TextExtractionError,
        match="Unable to extract text from PDF",
    ):
        extractor.extract(validated)


def test_repeated_extraction_consistency(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)

    first = extractor.extract(validated)
    second = extractor.extract(validated)

    assert first == second


def test_extracted_page_serialization(
    validator,
    extractor,
    scientific_pdf,
):
    validated = validator.validate(scientific_pdf)
    pages = extractor.extract(validated)

    for page in pages:
        restored = DocumentPage.model_validate_json(
            page.model_dump_json()
        )

        assert restored == page
