"""Unit tests for scientific document ingestion models."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from src.ingestion.models import (
    DocumentChunk,
    DocumentMetadata,
    DocumentPage,
    ScientificDocument,
)


@pytest.fixture
def metadata_data():
    """Provide valid scientific document metadata."""

    return {
        "document_id": "doc_test_001",
        "filename": "research_paper.pdf",
        "source_path": "/data/research_paper.pdf",
        "file_size_bytes": 2048,
        "file_hash": "a" * 64,
        "title": "Artificial Intelligence in Healthcare",
        "authors": ["A. Sharma", "R. Patel"],
        "subject": "Artificial Intelligence",
        "keywords": ["AI", "Healthcare"],
        "doi": "10.0000/example.001",
        "publication_year": 2025,
        "total_pages": 2,
    }


@pytest.fixture
def metadata(metadata_data):
    """Create a valid document metadata object."""

    return DocumentMetadata(**metadata_data)


@pytest.fixture
def pages():
    """Create valid page-level scientific content."""

    return [
        DocumentPage(
            document_id="doc_test_001",
            page_number=1,
            text="Artificial intelligence in healthcare.",
        ),
        DocumentPage(
            document_id="doc_test_001",
            page_number=2,
            text="The study evaluated 250 patients.",
        ),
    ]


@pytest.fixture
def chunk_data():
    """Provide valid document chunk data."""

    return {
        "chunk_id": "chunk_test_001",
        "document_id": "doc_test_001",
        "chunk_index": 0,
        "text": "The study evaluated 250 patients.",
        "start_page": 2,
        "end_page": 2,
        "section_title": "Methods",
        "metadata": {
            "filename": "research_paper.pdf",
            "publication_year": 2025,
        },
    }


# --------------------------------------------------
# DocumentMetadata tests
# --------------------------------------------------


def test_valid_document_metadata(metadata):
    assert metadata.document_id == "doc_test_001"
    assert metadata.filename == "research_paper.pdf"
    assert metadata.publication_year == 2025
    assert metadata.total_pages == 2
    assert len(metadata.authors) == 2
    assert len(metadata.keywords) == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("document_id", ""),
        ("filename", ""),
        ("source_path", ""),
        ("file_size_bytes", 0),
        ("file_size_bytes", -1),
        ("file_hash", "invalid_hash"),
        ("file_hash", "g" * 64),
        ("total_pages", 0),
        ("publication_year", 999),
        ("publication_year", 10000),
    ],
)
def test_invalid_document_metadata(
    metadata_data,
    field,
    value,
):
    metadata_data[field] = value

    with pytest.raises(ValidationError):
        DocumentMetadata(**metadata_data)


def test_metadata_optional_fields():
    metadata = DocumentMetadata(
        document_id="doc_minimal",
        filename="paper.pdf",
        source_path="/data/paper.pdf",
        file_size_bytes=1024,
        file_hash="b" * 64,
        total_pages=1,
    )

    assert metadata.title is None
    assert metadata.authors == []
    assert metadata.keywords == []
    assert metadata.doi is None
    assert metadata.publication_year is None


def test_metadata_timestamp(metadata):
    assert isinstance(metadata.ingested_at, datetime)
    assert metadata.ingested_at.tzinfo == timezone.utc


def test_metadata_mutable_defaults_are_independent():
    values = {
        "document_id": "doc_test",
        "filename": "paper.pdf",
        "source_path": "/data/paper.pdf",
        "file_size_bytes": 1024,
        "file_hash": "a" * 64,
        "total_pages": 1,
    }

    first = DocumentMetadata(**values)
    second = DocumentMetadata(**values)

    first.authors.append("Test Author")
    first.keywords.append("AI")

    assert second.authors == []
    assert second.keywords == []


# --------------------------------------------------
# DocumentPage tests
# --------------------------------------------------


def test_valid_document_page(pages):
    page = pages[0]

    assert page.document_id == "doc_test_001"
    assert page.page_number == 1
    assert page.extraction_method == "pymupdf"


def test_page_character_count():
    page = DocumentPage(
        document_id="doc_test",
        page_number=1,
        text="Scientific text",
    )

    assert page.character_count == 15


def test_page_word_count():
    page = DocumentPage(
        document_id="doc_test",
        page_number=1,
        text="The study evaluated 250 patients.",
    )

    assert page.word_count == 5


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\t", " \n\t "],
)
def test_empty_page_detection(text):
    page = DocumentPage(
        document_id="doc_test",
        page_number=1,
        text=text,
    )

    assert page.is_empty is True
    assert page.word_count == 0


def test_non_empty_page_detection(pages):
    assert pages[0].is_empty is False


@pytest.mark.parametrize("page_number", [0, -1])
def test_invalid_page_number(page_number):
    with pytest.raises(ValidationError):
        DocumentPage(
            document_id="doc_test",
            page_number=page_number,
            text="Scientific content",
        )


def test_empty_page_document_id():
    with pytest.raises(ValidationError):
        DocumentPage(
            document_id="",
            page_number=1,
            text="Scientific content",
        )


# --------------------------------------------------
# ScientificDocument tests
# --------------------------------------------------


def test_valid_scientific_document(metadata, pages):
    document = ScientificDocument(
        metadata=metadata,
        pages=pages,
    )

    assert len(document.pages) == 2
    assert document.metadata.document_id == "doc_test_001"


def test_document_full_text(metadata, pages):
    document = ScientificDocument(
        metadata=metadata,
        pages=pages,
    )

    expected = "\n\n".join(page.text for page in pages)

    assert document.full_text == expected


def test_document_total_characters(metadata, pages):
    document = ScientificDocument(
        metadata=metadata,
        pages=pages,
    )

    assert document.total_characters == sum(
        len(page.text) for page in pages
    )


def test_document_total_words(metadata, pages):
    document = ScientificDocument(
        metadata=metadata,
        pages=pages,
    )

    assert document.total_words == 10


def test_document_empty_page_count(metadata, pages):
    pages[1] = DocumentPage(
        document_id="doc_test_001",
        page_number=2,
        text="",
    )

    document = ScientificDocument(
        metadata=metadata,
        pages=pages,
    )

    assert document.empty_page_count == 1


def test_document_page_count_mismatch(metadata, pages):
    with pytest.raises(
        ValidationError,
        match="Extracted page count must match",
    ):
        ScientificDocument(
            metadata=metadata,
            pages=pages[:1],
        )


def test_document_identity_mismatch(metadata, pages):
    pages[1] = DocumentPage(
        document_id="different_document",
        page_number=2,
        text="Scientific content",
    )

    with pytest.raises(
        ValidationError,
        match="Page document_id must match",
    ):
        ScientificDocument(
            metadata=metadata,
            pages=pages,
        )


def test_document_incorrect_page_order(metadata, pages):
    with pytest.raises(
        ValidationError,
        match="Pages must be sequential",
    ):
        ScientificDocument(
            metadata=metadata,
            pages=list(reversed(pages)),
        )


def test_document_duplicate_page_number(metadata, pages):
    pages[1] = DocumentPage(
        document_id="doc_test_001",
        page_number=1,
        text="Duplicate page number",
    )

    with pytest.raises(ValidationError):
        ScientificDocument(
            metadata=metadata,
            pages=pages,
        )


def test_document_without_pages(metadata):
    with pytest.raises(ValidationError):
        ScientificDocument(
            metadata=metadata,
            pages=[],
        )


# --------------------------------------------------
# DocumentChunk tests
# --------------------------------------------------


def test_valid_document_chunk(chunk_data):
    chunk = DocumentChunk(**chunk_data)

    assert chunk.chunk_id == "chunk_test_001"
    assert chunk.document_id == "doc_test_001"
    assert chunk.chunk_index == 0
    assert chunk.start_page == 2
    assert chunk.end_page == 2
    assert chunk.section_title == "Methods"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunk_id", ""),
        ("document_id", ""),
        ("chunk_index", -1),
        ("text", ""),
        ("text", "   "),
        ("text", "\n\t"),
        ("start_page", 0),
        ("end_page", 0),
    ],
)
def test_invalid_document_chunk(
    chunk_data,
    field,
    value,
):
    chunk_data[field] = value

    with pytest.raises(ValidationError):
        DocumentChunk(**chunk_data)


def test_invalid_chunk_page_range(chunk_data):
    chunk_data["start_page"] = 5
    chunk_data["end_page"] = 3

    with pytest.raises(
        ValidationError,
        match="end_page must be greater than",
    ):
        DocumentChunk(**chunk_data)


def test_chunk_character_count(chunk_data):
    chunk = DocumentChunk(**chunk_data)

    assert chunk.character_count == len(chunk_data["text"])


def test_chunk_word_count(chunk_data):
    chunk = DocumentChunk(**chunk_data)

    assert chunk.word_count == 5


def test_chunk_metadata_preservation(chunk_data):
    chunk = DocumentChunk(**chunk_data)

    assert chunk.metadata["filename"] == "research_paper.pdf"
    assert chunk.metadata["publication_year"] == 2025


def test_chunk_serialization(chunk_data):
    chunk = DocumentChunk(**chunk_data)

    serialized = chunk.model_dump_json()

    restored = DocumentChunk.model_validate_json(
        serialized
    )

    assert restored == chunk


def test_document_serialization(metadata, pages):
    document = ScientificDocument(
        metadata=metadata,
        pages=pages,
    )

    serialized = document.model_dump_json()

    restored = ScientificDocument.model_validate_json(
        serialized
    )

    assert restored == document
