"""Defensive edge-case tests for scientific document chunking."""

import pytest

from src.ingestion.chunker import DocumentChunker


@pytest.fixture
def chunker():
    """Create a chunker with controlled settings."""

    return DocumentChunker(
        chunk_size=100,
        chunk_overlap=20,
    )


@pytest.mark.parametrize(
    "empty_text",
    [
        "",
        " ",
        "     ",
        "\n",
        "\t",
        "\r\n",
        " \n\t\r ",
        "\u00a0",
        "\u2003",
    ],
)
def test_split_empty_or_whitespace_text(
    chunker,
    empty_text,
):
    """Return no chunks for empty or whitespace-only text."""

    result = chunker._split_text(empty_text)

    assert isinstance(result, list)
    assert result == []
