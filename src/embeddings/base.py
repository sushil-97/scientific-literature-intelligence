"""Abstract provider interface for scientific text embeddings."""

from abc import ABC, abstractmethod

from src.embeddings.models import (
    EmbeddingRequest,
    EmbeddingResult,
)


class BaseEmbeddingProvider(ABC):
    """Define the common interface for embedding providers."""

    @abstractmethod
    def embed(
        self,
        request: EmbeddingRequest,
    ) -> EmbeddingResult:
        """Generate an embedding for a single text input."""

        raise NotImplementedError

    @abstractmethod
    def embed_batch(
        self,
        requests: list[EmbeddingRequest],
    ) -> list[EmbeddingResult]:
        """Generate embeddings for multiple text inputs."""

        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> bool:
        """Check whether the embedding provider is operational."""

        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release provider resources."""

        raise NotImplementedError
