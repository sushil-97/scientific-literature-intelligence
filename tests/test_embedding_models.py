"""Automated tests for scientific text embedding data models."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from src.embeddings.models import (
    DocumentEmbedding,
    EmbeddingRequest,
    EmbeddingResult,
    EmbeddingVector,
    QueryEmbedding,
)


@pytest.fixture
def valid_vector():
    """Create a valid numerical embedding vector."""

    return EmbeddingVector(
        values=[0.12, -0.45, 0.78],
        dimensions=3,
        model_id="test-embedding-model",
        provider="test-provider",
        normalized=False,
    )


@pytest.fixture
def document_embedding_data(valid_vector):
    """Create valid document embedding input data."""

    return {
        "chunk_id": "chunk_test_001",
        "document_id": "doc_test_001",
        "chunk_index": 0,
        "text": "Artificial intelligence improves cancer detection.",
        "start_page": 1,
        "end_page": 1,
        "vector": valid_vector,
        "metadata": {
            "title": "Scientific AI Study",
            "publication_year": 2025,
            "doi": "10.1234/example",
        },
    }


# Embedding request tests


def test_embedding_request_defaults():
    """Verify default embedding request settings."""

    request = EmbeddingRequest(text="Scientific research")

    assert request.text == "Scientific research"
    assert request.input_type == "document"
    assert request.normalize is None


@pytest.mark.parametrize("input_type", ["document", "query"])
def test_valid_embedding_input_types(input_type):
    """Accept supported embedding input types."""

    request = EmbeddingRequest(
        text="Scientific research",
        input_type=input_type,
    )

    assert request.input_type == input_type


@pytest.mark.parametrize("text", ["", " ", "\n", "\t", " \n\t "])
def test_invalid_embedding_request_text(text):
    """Reject empty and whitespace-only embedding inputs."""

    with pytest.raises(ValidationError):
        EmbeddingRequest(text=text)


def test_invalid_embedding_input_type():
    """Reject unsupported embedding input types."""

    with pytest.raises(ValidationError):
        EmbeddingRequest(
            text="Scientific research",
            input_type="unsupported",
        )


def test_embedding_request_normalization_disabled():
    """Allow normalization to be disabled."""

    request = EmbeddingRequest(
        text="Scientific research",
        normalize=False,
    )

    assert request.normalize is False


def test_embedding_request_preserves_original_text():
    """Preserve original scientific text."""

    text = "  p < 0.05; sample size = 250  "

    request = EmbeddingRequest(text=text)

    assert request.text == text


# Embedding vector tests


def test_valid_embedding_vector(valid_vector):
    """Validate a correctly constructed embedding vector."""

    assert valid_vector.values == [0.12, -0.45, 0.78]
    assert valid_vector.dimensions == 3
    assert valid_vector.model_id == "test-embedding-model"
    assert valid_vector.provider == "test-provider"
    assert valid_vector.normalized is False


@pytest.mark.parametrize("dimensions", [1, 2, 4, 1024])
def test_embedding_vector_dimension_mismatch(dimensions):
    """Reject inconsistent vector dimensions."""

    with pytest.raises(
        ValidationError,
        match="Embedding vector length must match declared dimensions",
    ):
        EmbeddingVector(
            values=[0.12, -0.45, 0.78],
            dimensions=dimensions,
            model_id="test-model",
            provider="test-provider",
        )


@pytest.mark.parametrize("dimensions", [0, -1, -100])
def test_invalid_embedding_dimensions(dimensions):
    """Reject non-positive embedding dimensions."""

    with pytest.raises(ValidationError):
        EmbeddingVector(
            values=[0.12],
            dimensions=dimensions,
            model_id="test-model",
            provider="test-provider",
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_embedding_values(invalid_value):
    """Reject NaN and infinite vector values."""

    with pytest.raises(
        ValidationError,
        match="Embedding vector must contain only finite numerical values",
    ):
        EmbeddingVector(
            values=[0.12, invalid_value, 0.78],
            dimensions=3,
            model_id="test-model",
            provider="test-provider",
        )


@pytest.mark.parametrize(
    "values",
    [
        [0.0],
        [0.0, 0.0, 0.0],
        [-0.0, 0.0, -0.0],
    ],
)
def test_zero_embedding_vectors(values):
    """Reject vectors containing only zero values."""

    with pytest.raises(
        ValidationError,
        match="Embedding vector must not contain only zero values",
    ):
        EmbeddingVector(
            values=values,
            dimensions=len(values),
            model_id="test-model",
            provider="test-provider",
        )


def test_empty_embedding_vector():
    """Reject an empty embedding vector."""

    with pytest.raises(ValidationError):
        EmbeddingVector(
            values=[],
            dimensions=1,
            model_id="test-model",
            provider="test-provider",
        )


def test_negative_embedding_values():
    """Accept valid negative numerical vector values."""

    vector = EmbeddingVector(
        values=[-0.1, -0.2, -0.3],
        dimensions=3,
        model_id="test-model",
        provider="test-provider",
    )

    assert vector.values == [-0.1, -0.2, -0.3]


def test_embedding_vector_with_partial_zero_values():
    """Accept vectors containing some zero values."""

    vector = EmbeddingVector(
        values=[0.0, 0.5, 0.0],
        dimensions=3,
        model_id="test-model",
        provider="test-provider",
    )

    assert vector.values == [0.0, 0.5, 0.0]


@pytest.mark.parametrize("dimensions", [256, 512, 1024])
def test_supported_vector_dimensions(dimensions):
    """Support different embedding vector dimensions."""

    vector = EmbeddingVector(
        values=[0.1] * dimensions,
        dimensions=dimensions,
        model_id="test-model",
        provider="test-provider",
    )

    assert len(vector.values) == dimensions
    assert vector.dimensions == dimensions


@pytest.mark.parametrize("field_name", ["model_id", "provider"])
def test_missing_vector_identity(field_name):
    """Reject empty model or provider identifiers."""

    data = {
        "values": [0.1, 0.2, 0.3],
        "dimensions": 3,
        "model_id": "test-model",
        "provider": "test-provider",
    }

    data[field_name] = ""

    with pytest.raises(ValidationError):
        EmbeddingVector(**data)


def test_normalized_vector_status():
    """Preserve the declared normalization status."""

    vector = EmbeddingVector(
        values=[1.0, 0.0, 0.0],
        dimensions=3,
        model_id="test-model",
        provider="test-provider",
        normalized=True,
    )

    assert vector.normalized is True


# Embedding result tests


def test_valid_embedding_result(valid_vector):
    """Validate embedding output and performance metrics."""

    result = EmbeddingResult(
        vector=valid_vector,
        input_type="document",
        input_token_count=25,
        duration_ms=12.5,
    )

    assert result.vector == valid_vector
    assert result.input_type == "document"
    assert result.input_token_count == 25
    assert result.duration_ms == 12.5


def test_embedding_result_optional_token_count(valid_vector):
    """Allow unavailable token consumption information."""

    result = EmbeddingResult(
        vector=valid_vector,
        input_type="query",
        duration_ms=5.0,
    )

    assert result.input_token_count is None


@pytest.mark.parametrize("token_count", [-1, -100])
def test_invalid_embedding_token_count(valid_vector, token_count):
    """Reject negative token consumption values."""

    with pytest.raises(ValidationError):
        EmbeddingResult(
            vector=valid_vector,
            input_type="document",
            input_token_count=token_count,
            duration_ms=10.0,
        )


@pytest.mark.parametrize(
    "duration",
    [-1.0, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_embedding_duration(valid_vector, duration):
    """Reject negative and non-finite durations."""

    with pytest.raises(ValidationError):
        EmbeddingResult(
            vector=valid_vector,
            input_type="document",
            duration_ms=duration,
        )


def test_zero_embedding_duration(valid_vector):
    """Accept zero-duration measurements."""

    result = EmbeddingResult(
        vector=valid_vector,
        input_type="query",
        duration_ms=0.0,
    )

    assert result.duration_ms == 0.0


def test_embedding_result_utc_timestamp(valid_vector):
    """Verify UTC timestamp generation."""

    before = datetime.now(timezone.utc)

    result = EmbeddingResult(
        vector=valid_vector,
        input_type="document",
        duration_ms=10.0,
    )

    after = datetime.now(timezone.utc)

    assert result.generated_at.tzinfo == timezone.utc
    assert before <= result.generated_at <= after


# Document embedding tests


def test_valid_document_embedding(document_embedding_data):
    """Validate document embedding construction."""

    embedding = DocumentEmbedding(**document_embedding_data)

    assert embedding.chunk_id == "chunk_test_001"
    assert embedding.document_id == "doc_test_001"
    assert embedding.chunk_index == 0
    assert embedding.start_page == 1
    assert embedding.end_page == 1
    assert embedding.vector.dimensions == 3


def test_document_embedding_metadata(document_embedding_data):
    """Preserve scientific document metadata."""

    embedding = DocumentEmbedding(**document_embedding_data)

    assert embedding.metadata["title"] == "Scientific AI Study"
    assert embedding.metadata["publication_year"] == 2025
    assert embedding.metadata["doi"] == "10.1234/example"


def test_document_embedding_default_metadata(document_embedding_data):
    """Create an empty metadata dictionary when omitted."""

    document_embedding_data.pop("metadata")

    embedding = DocumentEmbedding(**document_embedding_data)

    assert embedding.metadata == {}


@pytest.mark.parametrize("text", ["", " ", "\n", "\t"])
def test_invalid_document_embedding_text(
    document_embedding_data,
    text,
):
    """Reject empty scientific document content."""

    document_embedding_data["text"] = text

    with pytest.raises(ValidationError):
        DocumentEmbedding(**document_embedding_data)


def test_invalid_document_embedding_page_order(
    document_embedding_data,
):
    """Reject reversed source page boundaries."""

    document_embedding_data["start_page"] = 5
    document_embedding_data["end_page"] = 2

    with pytest.raises(
        ValidationError,
        match="end_page must be greater than or equal to start_page",
    ):
        DocumentEmbedding(**document_embedding_data)


def test_multi_page_document_embedding(document_embedding_data):
    """Accept valid multi-page source boundaries."""

    document_embedding_data["start_page"] = 2
    document_embedding_data["end_page"] = 5

    embedding = DocumentEmbedding(**document_embedding_data)

    assert embedding.start_page == 2
    assert embedding.end_page == 5


@pytest.mark.parametrize("field_name", ["start_page", "end_page"])
def test_invalid_document_embedding_page_number(
    document_embedding_data,
    field_name,
):
    """Reject non-positive source page numbers."""

    document_embedding_data[field_name] = 0

    with pytest.raises(ValidationError):
        DocumentEmbedding(**document_embedding_data)


def test_invalid_document_embedding_chunk_index(
    document_embedding_data,
):
    """Reject negative chunk indices."""

    document_embedding_data["chunk_index"] = -1

    with pytest.raises(ValidationError):
        DocumentEmbedding(**document_embedding_data)


@pytest.mark.parametrize("field_name", ["chunk_id", "document_id"])
def test_invalid_document_embedding_identity(
    document_embedding_data,
    field_name,
):
    """Reject empty source identifiers."""

    document_embedding_data[field_name] = ""

    with pytest.raises(ValidationError):
        DocumentEmbedding(**document_embedding_data)


def test_document_embedding_utc_timestamp(document_embedding_data):
    """Verify UTC document embedding timestamps."""

    embedding = DocumentEmbedding(**document_embedding_data)

    assert embedding.generated_at.tzinfo == timezone.utc


# Query embedding tests


def test_valid_query_embedding(valid_vector):
    """Associate a user question with an embedding vector."""

    query = "How does AI improve cancer detection?"

    embedding = QueryEmbedding(
        query=query,
        vector=valid_vector,
    )

    assert embedding.query == query
    assert embedding.vector == valid_vector


@pytest.mark.parametrize("query", ["", " ", "\n", "\t", " \n\t "])
def test_invalid_query_embedding(valid_vector, query):
    """Reject empty and whitespace-only user queries."""

    with pytest.raises(ValidationError):
        QueryEmbedding(
            query=query,
            vector=valid_vector,
        )


def test_query_embedding_preserves_original_query(valid_vector):
    """Preserve the original user query."""

    query = "  What does p < 0.05 indicate?  "

    embedding = QueryEmbedding(
        query=query,
        vector=valid_vector,
    )

    assert embedding.query == query


def test_query_embedding_utc_timestamp(valid_vector):
    """Verify UTC query embedding timestamps."""

    embedding = QueryEmbedding(
        query="Scientific research",
        vector=valid_vector,
    )

    assert embedding.generated_at.tzinfo == timezone.utc


# Serialization tests


def test_embedding_request_serialization():
    """Verify embedding request JSON round-trip."""

    request = EmbeddingRequest(
        text="Scientific research",
        input_type="query",
    )

    restored = EmbeddingRequest.model_validate_json(
        request.model_dump_json()
    )

    assert restored == request


def test_embedding_vector_serialization(valid_vector):
    """Verify embedding vector JSON round-trip."""

    restored = EmbeddingVector.model_validate_json(
        valid_vector.model_dump_json()
    )

    assert restored == valid_vector


def test_embedding_result_serialization(valid_vector):
    """Verify embedding result JSON round-trip."""

    result = EmbeddingResult(
        vector=valid_vector,
        input_type="document",
        input_token_count=20,
        duration_ms=10.5,
    )

    restored = EmbeddingResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_document_embedding_serialization(document_embedding_data):
    """Verify document embedding JSON round-trip."""

    embedding = DocumentEmbedding(**document_embedding_data)

    restored = DocumentEmbedding.model_validate_json(
        embedding.model_dump_json()
    )

    assert restored == embedding


def test_query_embedding_serialization(valid_vector):
    """Verify query embedding JSON round-trip."""

    embedding = QueryEmbedding(
        query="What is scientific intelligence?",
        vector=valid_vector,
    )

    restored = QueryEmbedding.model_validate_json(
        embedding.model_dump_json()
    )

    assert restored == embedding
