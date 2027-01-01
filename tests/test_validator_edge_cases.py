"""Defensive edge-case tests for scientific PDF validation."""

import hashlib
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest

from src.ingestion.exceptions import (
    CorruptedDocumentError,
    DocumentAccessError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
)
from src.ingestion.validator import DocumentValidator


@pytest.fixture
def validator():
    """Create a document validator."""

    return DocumentValidator()


@pytest.fixture
def valid_pdf(tmp_path):
    """Generate a valid PDF for defensive testing."""

    path = tmp_path / "research_paper.pdf"

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Scientific research content.",
        )

        document.save(str(path))

    return path


@pytest.fixture
def document_id(valid_pdf):
    """Generate the expected document identity."""

    file_hash = hashlib.sha256(
        valid_pdf.read_bytes()
    ).hexdigest()

    return f"doc_{file_hash}"


@pytest.fixture
def mock_pdf_document():
    """Simulate the properties of an opened PDF."""

    document = MagicMock()

    document.is_pdf = True
    document.needs_pass = False
    document.is_repaired = False
    document.page_count = 1

    document.__enter__.return_value = document
    document.__exit__.return_value = False

    return document


# --------------------------------------------------
# Filesystem accessibility failure
# --------------------------------------------------


def test_file_stat_access_failure(
    validator,
    valid_pdf,
    monkeypatch,
):
    original_stat = Path.stat

    def failed_stat(self, *args, **kwargs):
        if self == valid_pdf:
            raise PermissionError(
                "Simulated filesystem permission failure"
            )

        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(
        Path,
        "stat",
        failed_stat,
    )

    with pytest.raises(
        DocumentAccessError,
        match="Unable to access document",
    ) as exc_info:
        validator.validate(valid_pdf)

    assert isinstance(
        exc_info.value.__cause__,
        PermissionError,
    )


# --------------------------------------------------
# Invalid PDF content
# --------------------------------------------------


def test_non_pdf_document_content(
    validator,
    valid_pdf,
    document_id,
    mock_pdf_document,
    monkeypatch,
):
    mock_pdf_document.is_pdf = False

    monkeypatch.setattr(
        pymupdf,
        "open",
        lambda *args, **kwargs: mock_pdf_document,
    )

    with pytest.raises(
        UnsupportedFileTypeError,
        match="File content is not a valid PDF",
    ) as exc_info:
        validator.validate(valid_pdf)

    assert exc_info.value.document_id == document_id


# --------------------------------------------------
# Structurally damaged PDF
# --------------------------------------------------


def test_repaired_pdf_rejection(
    validator,
    valid_pdf,
    document_id,
    mock_pdf_document,
    monkeypatch,
):
    mock_pdf_document.is_repaired = True

    monkeypatch.setattr(
        pymupdf,
        "open",
        lambda *args, **kwargs: mock_pdf_document,
    )

    with pytest.raises(
        CorruptedDocumentError,
        match="PDF contains structural damage",
    ) as exc_info:
        validator.validate(valid_pdf)

    assert exc_info.value.document_id == document_id


# --------------------------------------------------
# Zero-page PDF
# --------------------------------------------------


def test_zero_page_pdf_rejection(
    validator,
    valid_pdf,
    document_id,
    mock_pdf_document,
    monkeypatch,
):
    mock_pdf_document.page_count = 0

    monkeypatch.setattr(
        pymupdf,
        "open",
        lambda *args, **kwargs: mock_pdf_document,
    )

    with pytest.raises(
        EmptyDocumentError,
        match="PDF contains no pages",
    ) as exc_info:
        validator.validate(valid_pdf)

    assert exc_info.value.document_id == document_id


# --------------------------------------------------
# PDF opening accessibility failure
# --------------------------------------------------


def test_pdf_open_access_failure(
    validator,
    valid_pdf,
    document_id,
    monkeypatch,
):
    def failed_open(*args, **kwargs):
        raise PermissionError(
            "Simulated PDF opening failure"
        )

    monkeypatch.setattr(
        pymupdf,
        "open",
        failed_open,
    )

    with pytest.raises(
        DocumentAccessError,
        match="PDF could not be accessed",
    ) as exc_info:
        validator.validate(valid_pdf)

    assert exc_info.value.document_id == document_id

    assert isinstance(
        exc_info.value.__cause__,
        PermissionError,
    )
