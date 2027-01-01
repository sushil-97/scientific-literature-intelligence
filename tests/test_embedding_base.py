"""Automated tests for abstract embedding provider interface."""

import pytest

from src.embeddings.base import BaseEmbeddingProvider
from src.embeddings.models import (
    EmbeddingRequest,
    EmbeddingResult,
    EmbeddingVector,
)


class IncompleteEmbeddingProvider(BaseEmbeddingProvider):
    """Provider intentionally missing abstract methods."""

    def embed(
        self,
        request: EmbeddingRequest,
    ) -> EmbeddingResult:
        raise NotImplementedError


class MockEmbeddingProvider(BaseEmbeddingProvider):
    """Complete mock implementation for interface testing."""

    def embed(
        self,
        request: EmbeddingRequest,
    ) -> EmbeddingResult:
        vector = EmbeddingVector(
            values=[0.1, 0.2, 0.3],
            dimensions=3,
            model_id="mock-model",
            provider="mock-provider",
        )

        return EmbeddingResult(
            vector=vector,
            input_type=request.input_type,
            input_token_count=10,
            duration_ms=1.0,
        )

    def embed_batch(
        self,
        requests: list[EmbeddingRequest],
    ) -> list[EmbeddingResult]:
        return [
            self.embed(request)
            for request in requests
        ]

    def health_check(self) -> bool:
        return True

    def close(self) -> None:
        return None


def test_abstract_provider_cannot_be_instantiated():
    """Prevent direct instantiation of the abstract provider."""

    with pytest.raises(TypeError):
        BaseEmbeddingProvider()


def test_incomplete_provider_cannot_be_instantiated():
    """Reject implementations missing required methods."""

    with pytest.raises(TypeError):
        IncompleteEmbeddingProvider()


def test_mock_provider_can_be_instantiated():
    """Accept a provider implementing every abstract method."""

    provider = MockEmbeddingProvider()

    assert isinstance(provider, BaseEmbeddingProvider)


def test_provider_single_embedding():
    """Verify single-text embedding generation."""

    provider = MockEmbeddingProvider()

    request = EmbeddingRequest(
        text="Scientific research",
    )

    result = provider.embed(request)

    assert isinstance(result, EmbeddingResult)
    assert result.input_type == "document"
    assert result.vector.model_id == "mock-model"
    assert result.vector.provider == "mock-provider"


def test_provider_query_embedding():
    """Verify query embedding generation."""

    provider = MockEmbeddingProvider()

    request = EmbeddingRequest(
        text="Find related scientific research",
        input_type="query",
    )

    result = provider.embed(request)

    assert result.input_type == "query"


def test_provider_batch_embedding():
    """Verify batch embedding generation."""

    provider = MockEmbeddingProvider()

    requests = [
        EmbeddingRequest(text="Research paper one"),
        EmbeddingRequest(text="Research paper two"),
        EmbeddingRequest(
            text="Scientific question",
            input_type="query",
        ),
    ]

    results = provider.embed_batch(requests)

    assert len(results) == 3
    assert all(
        isinstance(result, EmbeddingResult)
        for result in results
    )


def test_provider_empty_batch():
    """Verify that an empty batch returns an empty result."""

    provider = MockEmbeddingProvider()

    results = provider.embed_batch([])

    assert results == []


def test_provider_health_check():
    """Verify provider health-check interface."""

    provider = MockEmbeddingProvider()

    assert provider.health_check() is True


def test_provider_close():
    """Verify provider resource-cleanup interface."""

    provider = MockEmbeddingProvider()

    assert provider.close() is None


def test_provider_has_four_abstract_methods():
    """Verify the expected abstract interface."""

    assert BaseEmbeddingProvider.__abstractmethods__ == {
        "embed",
        "embed_batch",
        "health_check",
        "close",
    }


def test_mock_provider_inherits_abstract_interface():
    """Verify the mock implements the correct parent class."""

    assert issubclass(
        MockEmbeddingProvider,
        BaseEmbeddingProvider,
    )


def test_mock_provider_has_no_remaining_abstract_methods():
    """Verify the mock satisfies the complete interface."""

    assert MockEmbeddingProvider.__abstractmethods__ == frozenset()
