"""Integration tests for the scientific document ingestion pipeline."""

import hashlib

import pymupdf
import pytest

from src.ingestion.chunker import DocumentChunker
from src.ingestion.exceptions import (
    ChunkingError,
    CorruptedDocumentError,
    DocumentNotFoundError,
    DocumentProcessingError,
    NoExtractableTextError,
    TextExtractionError,
    UnsupportedFileTypeError,
)
from src.ingestion.models import ScientificDocument
from src.ingestion.pipeline import (
    DocumentIngestionPipeline,
    IngestionMetrics,
    IngestionResult,
)


@pytest.fixture
def pipeline():
    """Create a complete ingestion pipeline."""

    return DocumentIngestionPipeline(
        chunker=DocumentChunker(
            chunk_size=100,
            chunk_overlap=20,
        ),
    )


@pytest.fixture
def scientific_pdf(tmp_path):
    """Generate a multi-page scientific research paper."""

    path = tmp_path / "scientific_research.pdf"

    contents = [
        (
            "Introduction\n"
            "Published: 2025\n"
            "DOI: 10.1234/example.2025\n"
            "Artificial intelligence supports clinical research."
        ),
        (
            "Methods\n"
            "The study evaluated 250 patients.\n"
            "Researchers assessed model performance."
        ),
        (
            "Results\n"
            "Accuracy was 95.2% with p < 0.05.\n"
            "The findings demonstrated improved performance."
        ),
        (
            "Conclusion\n"
            "Further research is required to evaluate generalizability."
        ),
    ]

    with pymupdf.open() as document:
        for content in contents:
            page = document.new_page()
            page.insert_text((72, 72), content)

        document.set_metadata(
            {
                "title": "Artificial Intelligence in Healthcare",
                "author": "A. Sharma; R. Patel",
                "subject": "Machine Learning",
                "keywords": "AI, Healthcare, Research",
            }
        )

        document.save(str(path))

    return path


@pytest.fixture
def partially_blank_pdf(tmp_path):
    """Generate a document containing an empty page."""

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


# --------------------------------------------------
# Successful end-to-end ingestion
# --------------------------------------------------


def test_successful_document_ingestion(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    assert isinstance(result, IngestionResult)
    assert isinstance(result.document, ScientificDocument)
    assert isinstance(result.metrics, IngestionMetrics)
    assert len(result.chunks) > 0


def test_ingestion_with_string_path(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(str(scientific_pdf))

    assert result.document.metadata.total_pages == 4


def test_document_page_count(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    assert result.document.metadata.total_pages == 4
    assert len(result.document.pages) == 4
    assert result.metrics.total_pages == 4


def test_document_metadata_extraction(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    metadata = result.document.metadata

    assert metadata.title == (
        "Artificial Intelligence in Healthcare"
    )

    assert metadata.authors == ["A. Sharma", "R. Patel"]
    assert metadata.subject == "Machine Learning"
    assert metadata.doi == "10.1234/example.2025"
    assert metadata.publication_year == 2025

    assert metadata.keywords == [
        "AI",
        "Healthcare",
        "Research",
    ]


def test_document_hash_integrity(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    expected_hash = hashlib.sha256(
        scientific_pdf.read_bytes()
    ).hexdigest()

    assert result.document.metadata.file_hash == expected_hash

    assert result.document.metadata.document_id == (
        f"doc_{expected_hash}"
    )


def test_page_identity_consistency(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    document_id = result.document.metadata.document_id

    assert all(
        page.document_id == document_id
        for page in result.document.pages
    )


def test_page_order_preservation(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    assert [
        page.page_number
        for page in result.document.pages
    ] == [1, 2, 3, 4]


# --------------------------------------------------
# Scientific evidence preservation
# --------------------------------------------------


@pytest.mark.parametrize(
    "expected_text",
    [
        "250 patients",
        "95.2%",
        "p < 0.05",
        "Further research is required",
    ],
)
def test_scientific_evidence_preservation(
    pipeline,
    scientific_pdf,
    expected_text,
):
    result = pipeline.ingest(scientific_pdf)

    assert expected_text in result.document.full_text


def test_scientific_results_available_in_chunks(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    assert any(
        "95.2%" in chunk.text
        for chunk in result.chunks
    )

    assert any(
        "p < 0.05" in chunk.text
        for chunk in result.chunks
    )


def test_chunk_document_identity(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    document_id = result.document.metadata.document_id

    assert all(
        chunk.document_id == document_id
        for chunk in result.chunks
    )


def test_chunk_source_traceability(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    for chunk in result.chunks:
        source_page = result.document.pages[
            chunk.start_page - 1
        ]

        assert chunk.text in source_page.text
        assert chunk.start_page == chunk.end_page


def test_results_page_traceability(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    matching_chunks = [
        chunk
        for chunk in result.chunks
        if "95.2%" in chunk.text
    ]

    assert matching_chunks

    assert all(
        chunk.start_page == 3
        for chunk in matching_chunks
    )


def test_chunk_size_restrictions(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    assert all(
        0 < len(chunk.text) <= 100
        for chunk in result.chunks
    )


def test_chunk_metadata_consistency(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    metadata = result.document.metadata

    for chunk in result.chunks:
        assert chunk.metadata["filename"] == metadata.filename
        assert chunk.metadata["title"] == metadata.title
        assert chunk.metadata["doi"] == metadata.doi

        assert (
            chunk.metadata["publication_year"]
            == metadata.publication_year
        )


# --------------------------------------------------
# Ingestion metrics
# --------------------------------------------------


def test_total_chunk_metrics(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    assert result.metrics.total_chunks == len(result.chunks)


def test_total_character_metrics(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    expected = sum(
        len(page.text)
        for page in result.document.pages
    )

    assert result.metrics.total_characters == expected


def test_total_word_metrics(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    expected = sum(
        len(page.text.split())
        for page in result.document.pages
    )

    assert result.metrics.total_words == expected


def test_average_chunk_character_metrics(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    expected = round(
        sum(
            len(chunk.text)
            for chunk in result.chunks
        ) / len(result.chunks),
        2,
    )

    assert result.metrics.average_chunk_characters == expected


def test_ingestion_duration_metrics(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    assert result.metrics.duration_ms >= 0


def test_stage_duration_metrics(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    expected_stages = {
        "validation",
        "text_extraction",
        "metadata_extraction",
        "text_cleaning",
        "document_construction",
        "chunking",
    }

    durations = result.metrics.stage_durations_ms

    assert set(durations) == expected_stages

    assert all(
        duration >= 0
        for duration in durations.values()
    )


def test_empty_page_metrics(
    pipeline,
    partially_blank_pdf,
):
    result = pipeline.ingest(partially_blank_pdf)

    assert result.metrics.total_pages == 3
    assert result.metrics.empty_pages == 1

    assert result.document.pages[1].is_empty is True


def test_blank_page_chunk_traceability(
    pipeline,
    partially_blank_pdf,
):
    result = pipeline.ingest(partially_blank_pdf)

    assert [
        chunk.start_page
        for chunk in result.chunks
    ] == [1, 3]


# --------------------------------------------------
# Repeatability and data integrity
# --------------------------------------------------


def test_deterministic_document_identity(
    pipeline,
    scientific_pdf,
):
    first = pipeline.ingest(scientific_pdf)
    second = pipeline.ingest(scientific_pdf)

    assert (
        first.document.metadata.document_id
        == second.document.metadata.document_id
    )


def test_deterministic_chunk_identity(
    pipeline,
    scientific_pdf,
):
    first = pipeline.ingest(scientific_pdf)
    second = pipeline.ingest(scientific_pdf)

    assert [
        chunk.chunk_id
        for chunk in first.chunks
    ] == [
        chunk.chunk_id
        for chunk in second.chunks
    ]


def test_repeated_ingestion_content_consistency(
    pipeline,
    scientific_pdf,
):
    first = pipeline.ingest(scientific_pdf)
    second = pipeline.ingest(scientific_pdf)

    assert first.document.full_text == second.document.full_text
    assert first.chunks == second.chunks


def test_original_pdf_not_modified(
    pipeline,
    scientific_pdf,
):
    original_bytes = scientific_pdf.read_bytes()

    pipeline.ingest(scientific_pdf)

    assert scientific_pdf.read_bytes() == original_bytes


def test_ingestion_result_serialization(
    pipeline,
    scientific_pdf,
):
    result = pipeline.ingest(scientific_pdf)

    restored = IngestionResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


# --------------------------------------------------
# Invalid document handling
# --------------------------------------------------


def test_missing_document(
    pipeline,
    tmp_path,
):
    with pytest.raises(DocumentNotFoundError):
        pipeline.ingest(tmp_path / "missing.pdf")


def test_unsupported_file_type(
    pipeline,
    tmp_path,
):
    path = tmp_path / "document.txt"
    path.write_text("Scientific research content.")

    with pytest.raises(UnsupportedFileTypeError):
        pipeline.ingest(path)


def test_corrupted_document(
    pipeline,
    tmp_path,
):
    path = tmp_path / "corrupted.pdf"

    path.write_bytes(
        b"%PDF-1.7\nInvalid PDF content"
    )

    with pytest.raises(CorruptedDocumentError):
        pipeline.ingest(path)


def test_document_without_extractable_text(
    pipeline,
    tmp_path,
):
    path = tmp_path / "blank.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.save(str(path))

    with pytest.raises(NoExtractableTextError):
        pipeline.ingest(path)


# --------------------------------------------------
# Pipeline failure handling
# --------------------------------------------------


def test_extraction_failure_propagation(
    pipeline,
    scientific_pdf,
    monkeypatch,
):
    def failed_extraction(validated_document):
        raise TextExtractionError(
            "Simulated extraction failure",
            document_id=validated_document.document_id,
        )

    monkeypatch.setattr(
        pipeline.extractor,
        "extract",
        failed_extraction,
    )

    with pytest.raises(
        TextExtractionError,
        match="Simulated extraction failure",
    ) as exc_info:
        pipeline.ingest(scientific_pdf)

    assert exc_info.value.document_id is not None


def test_chunking_failure_propagation(
    pipeline,
    scientific_pdf,
    monkeypatch,
):
    def failed_chunking(document):
        raise ChunkingError(
            "Simulated chunking failure",
            document_id=document.metadata.document_id,
        )

    monkeypatch.setattr(
        pipeline.chunker,
        "chunk_document",
        failed_chunking,
    )

    with pytest.raises(
        ChunkingError,
        match="Simulated chunking failure",
    ):
        pipeline.ingest(scientific_pdf)


def test_unexpected_failure_wrapping(
    pipeline,
    scientific_pdf,
    monkeypatch,
):
    def unexpected_failure(pages):
        raise RuntimeError("Unexpected cleaning failure")

    monkeypatch.setattr(
        pipeline.cleaner,
        "clean_pages",
        unexpected_failure,
    )

    with pytest.raises(
        DocumentProcessingError,
        match="Document ingestion failed during text_cleaning",
    ) as exc_info:
        pipeline.ingest(scientific_pdf)

    assert isinstance(
        exc_info.value.__cause__,
        RuntimeError,
    )

    assert exc_info.value.document_id is not None


def test_pipeline_stops_after_extraction_failure(
    pipeline,
    scientific_pdf,
    monkeypatch,
):
    def failed_extraction(validated_document):
        raise TextExtractionError(
            "Extraction failed",
            document_id=validated_document.document_id,
        )

    def unexpected_metadata_call(*args, **kwargs):
        pytest.fail(
            "Metadata extraction must not run after extraction failure"
        )

    monkeypatch.setattr(
        pipeline.extractor,
        "extract",
        failed_extraction,
    )

    monkeypatch.setattr(
        pipeline.metadata_extractor,
        "extract",
        unexpected_metadata_call,
    )

    with pytest.raises(TextExtractionError):
        pipeline.ingest(scientific_pdf)


def test_pipeline_recovery_after_failed_ingestion(
    pipeline,
    scientific_pdf,
    tmp_path,
):
    with pytest.raises(DocumentNotFoundError):
        pipeline.ingest(tmp_path / "missing.pdf")

    result = pipeline.ingest(scientific_pdf)

    assert isinstance(result, IngestionResult)
    assert result.metrics.total_pages == 4
    assert result.metrics.total_chunks > 0
