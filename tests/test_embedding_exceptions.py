"""Automated tests for embedding exception hierarchy."""

import pytest

from src.embeddings.exceptions import (
    EmbeddingAuthenticationError,
    EmbeddingBatchError,
    EmbeddingConfigurationError,
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingGenerationError,
    EmbeddingInputError,
    EmbeddingInputSizeError,
    EmbeddingProviderError,
    EmbeddingRateLimitError,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
)


@pytest.mark.parametrize(
    "exception_class,error_code",
    [
        (EmbeddingError, "EMBEDDING_ERROR"),
        (
            EmbeddingConfigurationError,
            "EMBEDDING_CONFIGURATION_ERROR",
        ),
        (EmbeddingInputError, "EMBEDDING_INPUT_ERROR"),
        (
            EmbeddingInputSizeError,
            "EMBEDDING_INPUT_SIZE_ERROR",
        ),
        (
            EmbeddingGenerationError,
            "EMBEDDING_GENERATION_ERROR",
        ),
        (
            EmbeddingProviderError,
            "EMBEDDING_PROVIDER_ERROR",
        ),
        (
            EmbeddingAuthenticationError,
            "EMBEDDING_AUTHENTICATION_ERROR",
        ),
        (
            EmbeddingRateLimitError,
            "EMBEDDING_RATE_LIMIT_ERROR",
        ),
        (
            EmbeddingTimeoutError,
            "EMBEDDING_TIMEOUT_ERROR",
        ),
        (
            EmbeddingResponseError,
            "EMBEDDING_RESPONSE_ERROR",
        ),
        (
            EmbeddingDimensionError,
            "EMBEDDING_DIMENSION_ERROR",
        ),
        (
            EmbeddingBatchError,
            "EMBEDDING_BATCH_ERROR",
        ),
    ],
)
def test_exception_error_codes(exception_class, error_code):
    """Verify every exception exposes its correct error code."""

    error = exception_class("Test embedding failure")

    assert error.error_code == error_code


@pytest.mark.parametrize(
    "exception_class",
    [
        EmbeddingError,
        EmbeddingConfigurationError,
        EmbeddingInputError,
        EmbeddingInputSizeError,
        EmbeddingGenerationError,
        EmbeddingProviderError,
        EmbeddingAuthenticationError,
        EmbeddingRateLimitError,
        EmbeddingTimeoutError,
        EmbeddingResponseError,
        EmbeddingDimensionError,
        EmbeddingBatchError,
    ],
)
def test_all_exceptions_inherit_from_base(exception_class):
    """Verify all embedding exceptions inherit from EmbeddingError."""

    error = exception_class("Test failure")

    assert isinstance(error, EmbeddingError)
    assert isinstance(error, Exception)


def test_base_exception_message():
    error = EmbeddingError("Embedding failed")

    assert str(error) == "Embedding failed"
    assert error.message == "Embedding failed"


def test_base_exception_document_identity():
    error = EmbeddingError(
        "Embedding failed",
        document_id="doc_test_001",
    )

    assert error.document_id == "doc_test_001"


def test_base_exception_without_document_identity():
    error = EmbeddingError("Embedding failed")

    assert error.document_id is None


def test_exception_preserves_original_message():
    message = "AWS Bedrock request was throttled"

    error = EmbeddingRateLimitError(message)

    assert str(error) == message
    assert error.message == message


@pytest.mark.parametrize(
    "exception_class,parent_class",
    [
        (EmbeddingInputSizeError, EmbeddingInputError),
        (EmbeddingProviderError, EmbeddingGenerationError),
        (EmbeddingResponseError, EmbeddingGenerationError),
        (EmbeddingBatchError, EmbeddingGenerationError),
        (EmbeddingAuthenticationError, EmbeddingProviderError),
        (EmbeddingRateLimitError, EmbeddingProviderError),
        (EmbeddingTimeoutError, EmbeddingProviderError),
        (EmbeddingDimensionError, EmbeddingResponseError),
    ],
)
def test_exception_inheritance_relationships(
    exception_class,
    parent_class,
):
    """Verify specialized exception inheritance."""

    error = exception_class("Test failure")

    assert isinstance(error, parent_class)


@pytest.mark.parametrize(
    "exception_class",
    [
        EmbeddingError,
        EmbeddingConfigurationError,
        EmbeddingInputError,
        EmbeddingInputSizeError,
        EmbeddingGenerationError,
        EmbeddingProviderError,
        EmbeddingAuthenticationError,
        EmbeddingRateLimitError,
        EmbeddingTimeoutError,
        EmbeddingResponseError,
        EmbeddingDimensionError,
        EmbeddingBatchError,
    ],
)
def test_exception_dictionary_serialization(exception_class):
    """Verify structured error serialization."""

    error = exception_class(
        "Test embedding failure",
        document_id="doc_test_001",
    )

    result = error.to_dict()

    assert result == {
        "error_code": error.error_code,
        "message": "Test embedding failure",
        "document_id": "doc_test_001",
    }


def test_exception_serialization_without_document_identity():
    error = EmbeddingError("General embedding failure")

    result = error.to_dict()

    assert result == {
        "error_code": "EMBEDDING_ERROR",
        "message": "General embedding failure",
        "document_id": None,
    }


def test_exception_can_be_raised_and_caught():
    with pytest.raises(
        EmbeddingRateLimitError,
        match="Request throttled",
    ):
        raise EmbeddingRateLimitError("Request throttled")


def test_specific_exception_can_be_caught_by_parent():
    with pytest.raises(EmbeddingProviderError):
        raise EmbeddingRateLimitError("Request throttled")


def test_all_embedding_errors_can_be_caught_by_base():
    with pytest.raises(EmbeddingError):
        raise EmbeddingDimensionError("Invalid dimensions")


def test_exception_document_identity_is_preserved():
    document_id = "doc_scientific_123"

    error = EmbeddingDimensionError(
        "Invalid vector dimensions",
        document_id=document_id,
    )

    assert error.document_id == document_id
    assert error.to_dict()["document_id"] == document_id


def test_exception_message_is_preserved_in_serialization():
    message = "Embedding provider returned an invalid response"

    error = EmbeddingResponseError(message)

    assert error.to_dict()["message"] == message


def test_exception_is_standard_python_exception():
    error = EmbeddingConfigurationError("Invalid configuration")

    assert isinstance(error, Exception)
    assert error.args == ("Invalid configuration",)
