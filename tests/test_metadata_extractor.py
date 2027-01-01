"""Unit tests for scientific document metadata extraction."""

import pymupdf
import pytest

from src.ingestion.exceptions import MetadataExtractionError
from src.ingestion.metadata_extractor import MetadataExtractor
from src.ingestion.models import DocumentMetadata
from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.validator import DocumentValidator


@pytest.fixture
def extractor():
    """Create a metadata extractor."""

    return MetadataExtractor()


@pytest.fixture
def pdf_factory(tmp_path):
    """Generate scientific PDFs with configurable metadata."""

    def create_pdf(
        metadata=None,
        text="Scientific research content.",
    ):
        path = tmp_path / "scientific_paper.pdf"

        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 72), text)

            if metadata:
                document.set_metadata(metadata)

            document.save(str(path))

        validated = DocumentValidator().validate(path)
        pages = PDFExtractor().extract(validated)

        return validated, pages

    return create_pdf


@pytest.fixture
def scientific_document(pdf_factory):
    """Generate a scientific PDF with bibliographic metadata."""

    return pdf_factory(
        metadata={
            "title": "Artificial Intelligence in Healthcare",
            "author": "A. Sharma; R. Patel",
            "subject": "Machine Learning",
            "keywords": "AI, Healthcare; Machine Learning",
        },
        text=(
            "Published: 2025\n"
            "DOI: 10.1234/example.2025\n"
            "The study evaluated 250 patients."
        ),
    )


def test_successful_metadata_extraction(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    result = extractor.extract(validated, pages)

    assert isinstance(result, DocumentMetadata)


def test_title_extraction(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    result = extractor.extract(validated, pages)

    assert result.title == (
        "Artificial Intelligence in Healthcare"
    )


def test_author_extraction(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    result = extractor.extract(validated, pages)

    assert result.authors == ["A. Sharma", "R. Patel"]


def test_subject_extraction(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    result = extractor.extract(validated, pages)

    assert result.subject == "Machine Learning"


def test_keyword_extraction(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    result = extractor.extract(validated, pages)

    assert result.keywords == [
        "AI",
        "Healthcare",
        "Machine Learning",
    ]


def test_doi_extraction(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    result = extractor.extract(validated, pages)

    assert result.doi == "10.1234/example.2025"


def test_publication_year_extraction(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    result = extractor.extract(validated, pages)

    assert result.publication_year == 2025


def test_document_identity_preservation(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    result = extractor.extract(validated, pages)

    assert result.document_id == validated.document_id
    assert result.file_hash == validated.file_hash
    assert result.filename == validated.filename
    assert result.source_path == validated.source_path
    assert result.file_size_bytes == validated.file_size_bytes
    assert result.total_pages == validated.total_pages


def test_missing_optional_metadata(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory()

    result = extractor.extract(validated, pages)

    assert result.title is None
    assert result.authors == []
    assert result.subject is None
    assert result.keywords == []
    assert result.doi is None
    assert result.publication_year is None


@pytest.mark.parametrize(
    "placeholder",
    ["Unknown", "Untitled", "None", "N/A", "Null"],
)
def test_invalid_metadata_placeholders(
    extractor,
    pdf_factory,
    placeholder,
):
    validated, pages = pdf_factory(
        metadata={"title": placeholder},
    )

    result = extractor.extract(validated, pages)

    assert result.title is None


def test_metadata_whitespace_normalization(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        metadata={
            "title": "  Artificial   Intelligence  ",
        },
    )

    result = extractor.extract(validated, pages)

    assert result.title == "Artificial Intelligence"


def test_duplicate_author_removal(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        metadata={
            "author": "A. Sharma; R. Patel; A. Sharma",
        },
    )

    result = extractor.extract(validated, pages)

    assert result.authors == ["A. Sharma", "R. Patel"]


def test_author_separator_handling(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        metadata={
            "author": "A. Sharma | R. Patel; S. Kumar",
        },
    )

    result = extractor.extract(validated, pages)

    assert result.authors == [
        "A. Sharma",
        "R. Patel",
        "S. Kumar",
    ]


def test_duplicate_keyword_removal(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        metadata={
            "keywords": "AI, Healthcare; AI | Healthcare",
        },
    )

    result = extractor.extract(validated, pages)

    assert result.keywords == ["AI", "Healthcare"]


@pytest.mark.parametrize(
    ("text", "expected_doi"),
    [
        (
            "DOI: 10.1234/EXAMPLE.2025",
            "10.1234/example.2025",
        ),
        (
            "DOI: 10.1234/example.2025.",
            "10.1234/example.2025",
        ),
        (
            "https://doi.org/10.1234/example.2025",
            "10.1234/example.2025",
        ),
        (
            "DOI: (10.1234/example.2025)",
            "10.1234/example.2025",
        ),
    ],
)
def test_doi_normalization(
    extractor,
    pdf_factory,
    text,
    expected_doi,
):
    validated, pages = pdf_factory(text=text)

    result = extractor.extract(validated, pages)

    assert result.doi == expected_doi


def test_doi_from_embedded_metadata(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        metadata={
            "subject": "DOI: 10.1234/example.2025",
        },
    )

    result = extractor.extract(validated, pages)

    assert result.doi == "10.1234/example.2025"


def test_repeated_identical_doi(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        metadata={
            "subject": "10.1234/example.2025",
        },
        text="DOI: 10.1234/example.2025",
    )

    result = extractor.extract(validated, pages)

    assert result.doi == "10.1234/example.2025"


def test_ambiguous_doi_candidates(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        text=(
            "DOI: 10.1234/example.2025\n"
            "Reference: 10.5678/another.2024"
        ),
    )

    result = extractor.extract(validated, pages)

    assert result.doi is None


def test_conflicting_doi_sources(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        metadata={
            "subject": "10.1234/example.2025",
        },
        text="DOI: 10.5678/another.2024",
    )

    result = extractor.extract(validated, pages)

    assert result.doi is None


def test_invalid_doi_pattern(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        text="DOI: 10.12/invalid",
    )

    result = extractor.extract(validated, pages)

    assert result.doi is None


@pytest.mark.parametrize(
    "text",
    [
        "Published: 2025",
        "Published online: 2025",
        "Publication year: 2025",
        "Published in 2025",
    ],
)
def test_publication_year_formats(
    extractor,
    pdf_factory,
    text,
):
    validated, pages = pdf_factory(text=text)

    result = extractor.extract(validated, pages)

    assert result.publication_year == 2025


def test_ambiguous_publication_year(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        text=(
            "Published: 2024\n"
            "Publication year: 2025"
        ),
    )

    result = extractor.extract(validated, pages)

    assert result.publication_year is None


def test_study_year_not_publication_year(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        text="The study was conducted in 2022.",
    )

    result = extractor.extract(validated, pages)

    assert result.publication_year is None


def test_creation_date_not_publication_year(
    extractor,
    pdf_factory,
):
    validated, pages = pdf_factory(
        metadata={
            "creationDate": "D:20250101000000",
        },
    )

    result = extractor.extract(validated, pages)

    assert result.publication_year is None


def test_page_count_mismatch(
    extractor,
    scientific_document,
):
    validated, _ = scientific_document

    with pytest.raises(
        MetadataExtractionError,
        match="Page count does not match",
    ):
        extractor.extract(validated, [])


def test_page_identity_mismatch(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    pages[0] = pages[0].model_copy(
        update={"document_id": "different_document"},
    )

    with pytest.raises(
        MetadataExtractionError,
        match="Page identity or ordering is inconsistent",
    ):
        extractor.extract(validated, pages)


def test_page_number_mismatch(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    pages[0] = pages[0].model_copy(
        update={"page_number": 2},
    )

    with pytest.raises(MetadataExtractionError):
        extractor.extract(validated, pages)


def test_document_modified_after_validation(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    from pathlib import Path

    path = Path(validated.source_path)

    content = bytearray(path.read_bytes())
    content[0] ^= 1
    path.write_bytes(content)

    with pytest.raises(
        MetadataExtractionError,
        match="Document content changed after validation",
    ):
        extractor.extract(validated, pages)


def test_metadata_extraction_failure(
    extractor,
    scientific_document,
    monkeypatch,
):
    validated, pages = scientific_document

    def failed_open(*args, **kwargs):
        raise RuntimeError("Simulated metadata failure")

    monkeypatch.setattr(pymupdf, "open", failed_open)

    with pytest.raises(
        MetadataExtractionError,
        match="Unable to extract scientific document metadata",
    ):
        extractor.extract(validated, pages)


def test_metadata_serialization(
    extractor,
    scientific_document,
):
    validated, pages = scientific_document

    result = extractor.extract(validated, pages)

    restored = DocumentMetadata.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result
