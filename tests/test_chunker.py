"""Unit tests for scientific document chunking."""

import pytest

from src.ingestion.chunker import DocumentChunker
from src.ingestion.exceptions import ChunkingError
from src.ingestion.models import (
    DocumentChunk,
    DocumentMetadata,
    DocumentPage,
    ScientificDocument,
)


@pytest.fixture
def document_factory():
    """Create scientific documents with configurable pages."""

    def create_document(
        page_texts,
        document_id="doc_test_001",
    ):
        metadata = DocumentMetadata(
            document_id=document_id,
            filename="research_paper.pdf",
            source_path="/data/research_paper.pdf",
            file_size_bytes=2048,
            file_hash="a" * 64,
            title="Artificial Intelligence in Healthcare",
            authors=["A. Sharma", "R. Patel"],
            doi="10.1234/example.2025",
            publication_year=2025,
            total_pages=len(page_texts),
        )

        pages = [
            DocumentPage(
                document_id=document_id,
                page_number=index,
                text=text,
            )
            for index, text in enumerate(
                page_texts,
                start=1,
            )
        ]

        return ScientificDocument(
            metadata=metadata,
            pages=pages,
        )

    return create_document


@pytest.fixture
def chunker():
    """Create a chunker with explicit test settings."""

    return DocumentChunker(
        chunk_size=100,
        chunk_overlap=20,
    )


@pytest.fixture
def scientific_document(document_factory):
    """Create a multi-page scientific document."""

    return document_factory(
        [
            (
                "Artificial intelligence is transforming healthcare. "
                "Machine learning supports clinical decision-making. "
                "Researchers evaluate model performance."
            ),
            (
                "The study evaluated 250 patients. "
                "Accuracy was 95.2% with p < 0.05. "
                "The findings demonstrated improved performance."
            ),
            (
                "Further research is required. "
                "Future studies should evaluate generalizability."
            ),
        ]
    )


# --------------------------------------------------
# Chunking configuration
# --------------------------------------------------


def test_valid_chunking_configuration(chunker):
    assert chunker.chunk_size == 100
    assert chunker.chunk_overlap == 20


@pytest.mark.parametrize("chunk_size", [0, -1, -100])
def test_invalid_chunk_size(chunk_size):
    with pytest.raises(
        ValueError,
        match="Chunk size must be positive",
    ):
        DocumentChunker(
            chunk_size=chunk_size,
            chunk_overlap=0,
        )


@pytest.mark.parametrize("overlap", [-1, -20])
def test_negative_chunk_overlap(overlap):
    with pytest.raises(
        ValueError,
        match="Chunk overlap cannot be negative",
    ):
        DocumentChunker(
            chunk_size=100,
            chunk_overlap=overlap,
        )


@pytest.mark.parametrize("overlap", [100, 101, 200])
def test_invalid_chunk_overlap(overlap):
    with pytest.raises(
        ValueError,
        match="Chunk overlap must be smaller",
    ):
        DocumentChunker(
            chunk_size=100,
            chunk_overlap=overlap,
        )


def test_zero_overlap_configuration():
    chunker = DocumentChunker(
        chunk_size=100,
        chunk_overlap=0,
    )

    assert chunker.chunk_overlap == 0


# --------------------------------------------------
# Basic chunk generation
# --------------------------------------------------


def test_successful_chunk_generation(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    assert len(chunks) > 0

    assert all(
        isinstance(chunk, DocumentChunk)
        for chunk in chunks
    )


def test_short_document_single_chunk(
    chunker,
    document_factory,
):
    text = "The study evaluated 250 patients."

    document = document_factory([text])

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].text == text


def test_exact_chunk_size(
    chunker,
    document_factory,
):
    text = "A" * 100

    document = document_factory([text])

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert len(chunks[0].text) == 100


def test_long_document_multiple_chunks(
    chunker,
    document_factory,
):
    document = document_factory(
        ["Scientific research findings. " * 30]
    )

    chunks = chunker.chunk_document(document)

    assert len(chunks) > 1


def test_maximum_chunk_size(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    assert all(
        len(chunk.text) <= chunker.chunk_size
        for chunk in chunks
    )


def test_no_empty_chunks(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    assert all(
        chunk.text.strip()
        for chunk in chunks
    )


def test_chunk_whitespace_normalization(
    chunker,
    document_factory,
):
    document = document_factory(
        ["   Scientific research content.   "]
    )

    chunks = chunker.chunk_document(document)

    assert chunks[0].text == (
        "Scientific research content."
    )


# --------------------------------------------------
# Boundary and overlap testing
# --------------------------------------------------


def test_sentence_boundary_preference(
    document_factory,
):
    chunker = DocumentChunker(
        chunk_size=80,
        chunk_overlap=0,
    )

    first_sentence = (
        "Artificial intelligence supports clinical research."
    )

    second_sentence = (
        "The study evaluated 250 patients."
    )

    document = document_factory(
        [f"{first_sentence} {second_sentence}"]
    )

    chunks = chunker.chunk_document(document)

    assert chunks[0].text == first_sentence
    assert chunks[1].text == second_sentence


def test_paragraph_boundary_preference(
    document_factory,
):
    chunker = DocumentChunker(
        chunk_size=80,
        chunk_overlap=0,
    )

    first_paragraph = (
        "Artificial intelligence supports clinical research."
    )

    second_paragraph = (
        "The study evaluated 250 patients."
    )

    document = document_factory(
        [f"{first_paragraph}\n\n{second_paragraph}"]
    )

    chunks = chunker.chunk_document(document)

    assert chunks[0].text == first_paragraph
    assert chunks[1].text == second_paragraph


def test_overlapping_context(document_factory):
    chunker = DocumentChunker(
        chunk_size=20,
        chunk_overlap=10,
    )

    document = document_factory(
        ["alpha beta gamma delta epsilon zeta eta theta"]
    )

    chunks = chunker.chunk_document(document)

    assert len(chunks) > 1

    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())

    assert first_words.intersection(second_words)


def test_zero_overlap(document_factory):
    chunker = DocumentChunker(
        chunk_size=20,
        chunk_overlap=0,
    )

    document = document_factory(
        ["alpha beta gamma delta epsilon zeta eta theta"]
    )

    chunks = chunker.chunk_document(document)

    reconstructed = " ".join(
        chunk.text for chunk in chunks
    )

    assert reconstructed == document.pages[0].text


def test_long_unbroken_text(
    chunker,
    document_factory,
):
    text = "A" * 350

    document = document_factory([text])

    chunks = chunker.chunk_document(document)

    assert len(chunks) > 1

    assert all(
        len(chunk.text) <= chunker.chunk_size
        for chunk in chunks
    )

    assert sum(
        len(chunk.text) for chunk in chunks
    ) >= len(text)


def test_high_overlap_terminates(document_factory):
    chunker = DocumentChunker(
        chunk_size=20,
        chunk_overlap=19,
    )

    document = document_factory(
        ["Scientific research content. " * 5]
    )

    chunks = chunker.chunk_document(document)

    assert len(chunks) > 0

    assert all(
        len(chunk.text) <= 20
        for chunk in chunks
    )


def test_scientific_word_coverage(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    original_words = set(
        scientific_document.full_text.split()
    )

    chunk_words = {
        word
        for chunk in chunks
        for word in chunk.text.split()
    }

    assert original_words.issubset(chunk_words)


# --------------------------------------------------
# Document identity and source traceability
# --------------------------------------------------


def test_document_identity_preservation(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    assert all(
        chunk.document_id
        == scientific_document.metadata.document_id
        for chunk in chunks
    )


def test_sequential_chunk_indices(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    assert [
        chunk.chunk_index for chunk in chunks
    ] == list(range(len(chunks)))


def test_chunk_id_format(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    for chunk in chunks:
        assert chunk.chunk_id.startswith("chunk_")

        hash_value = chunk.chunk_id.removeprefix(
            "chunk_"
        )

        assert len(hash_value) == 64

        assert all(
            character in "0123456789abcdef"
            for character in hash_value
        )


def test_unique_chunk_identifiers(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    chunk_ids = [
        chunk.chunk_id for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_deterministic_chunk_identifiers(
    chunker,
    scientific_document,
):
    first = chunker.chunk_document(scientific_document)
    second = chunker.chunk_document(scientific_document)

    assert [
        chunk.chunk_id for chunk in first
    ] == [
        chunk.chunk_id for chunk in second
    ]


def test_different_document_chunk_identifiers(
    chunker,
    document_factory,
):
    text = "Identical scientific research content."

    first_document = document_factory(
        [text],
        document_id="doc_first",
    )

    second_document = document_factory(
        [text],
        document_id="doc_second",
    )

    first = chunker.chunk_document(first_document)
    second = chunker.chunk_document(second_document)

    assert first[0].chunk_id != second[0].chunk_id


def test_changed_content_changes_chunk_identifier(
    chunker,
    document_factory,
):
    first_document = document_factory(
        ["Accuracy was 95.2%."]
    )

    second_document = document_factory(
        ["Accuracy was 85.2%."]
    )

    first = chunker.chunk_document(first_document)
    second = chunker.chunk_document(second_document)

    assert first[0].chunk_id != second[0].chunk_id


def test_page_boundary_preservation(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    assert all(
        chunk.start_page == chunk.end_page
        for chunk in chunks
    )


def test_page_number_traceability(
    chunker,
    document_factory,
):
    document = document_factory(
        [
            "Introduction content.",
            "Methods content.",
            "Results content.",
        ]
    )

    chunks = chunker.chunk_document(document)

    assert [
        chunk.start_page for chunk in chunks
    ] == [1, 2, 3]


def test_chunk_text_belongs_to_source_page(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    for chunk in chunks:
        source_page = scientific_document.pages[
            chunk.start_page - 1
        ]

        assert chunk.text in source_page.text


# --------------------------------------------------
# Scientific information and metadata
# --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Accuracy was 95.2%.",
        "p < 0.05",
        "The study evaluated 250 patients.",
        "Concentration was 10⁻⁶ mol/L.",
        "β = 0.82",
        "95% CI [1.2, 3.4]",
        "H₂O and CO₂ concentrations.",
        "Temperature was −12.5°C.",
    ],
)
def test_scientific_information_preservation(
    chunker,
    document_factory,
    text,
):
    document = document_factory([text])

    chunks = chunker.chunk_document(document)

    assert chunks[0].text == text


def test_chunk_metadata_preservation(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    for chunk in chunks:
        assert chunk.metadata["filename"] == (
            scientific_document.metadata.filename
        )

        assert chunk.metadata["title"] == (
            scientific_document.metadata.title
        )

        assert chunk.metadata["doi"] == (
            scientific_document.metadata.doi
        )

        assert chunk.metadata["publication_year"] == 2025


def test_chunking_strategy_metadata(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    for chunk in chunks:
        assert chunk.metadata["chunking_strategy"] == (
            "page_boundary_aware"
        )

        assert chunk.metadata["chunk_size"] == 100
        assert chunk.metadata["chunk_overlap"] == 20


# --------------------------------------------------
# Empty pages and failure handling
# --------------------------------------------------


def test_blank_pages_are_skipped(
    chunker,
    document_factory,
):
    document = document_factory(
        [
            "Introduction content.",
            "",
            "Results content.",
        ]
    )

    chunks = chunker.chunk_document(document)

    assert [
        chunk.start_page for chunk in chunks
    ] == [1, 3]


def test_whitespace_pages_are_skipped(
    chunker,
    document_factory,
):
    document = document_factory(
        [
            "Scientific content.",
            " \n\t ",
        ]
    )

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].start_page == 1


def test_document_without_chunkable_text(
    chunker,
    document_factory,
):
    document = document_factory(
        ["", " ", "\n\t"]
    )

    with pytest.raises(
        ChunkingError,
        match="Document contains no chunkable text",
    ):
        chunker.chunk_document(document)


def test_chunking_failure_handling(
    chunker,
    scientific_document,
    monkeypatch,
):
    def failed_split(text):
        raise ValueError("Simulated chunking failure")

    monkeypatch.setattr(
        chunker,
        "_split_text",
        failed_split,
    )

    with pytest.raises(
        ChunkingError,
        match="Unable to generate scientific document chunks",
    ) as exc_info:
        chunker.chunk_document(scientific_document)

    assert exc_info.value.document_id == (
        scientific_document.metadata.document_id
    )


# --------------------------------------------------
# Repeatability and serialization
# --------------------------------------------------


def test_chunking_repeatability(
    chunker,
    scientific_document,
):
    first = chunker.chunk_document(scientific_document)
    second = chunker.chunk_document(scientific_document)

    assert first == second


def test_original_document_not_modified(
    chunker,
    scientific_document,
):
    original = scientific_document.model_dump()

    chunker.chunk_document(scientific_document)

    assert scientific_document.model_dump() == original


def test_chunk_serialization(
    chunker,
    scientific_document,
):
    chunks = chunker.chunk_document(scientific_document)

    for chunk in chunks:
        restored = DocumentChunk.model_validate_json(
            chunk.model_dump_json()
        )

        assert restored == chunk
