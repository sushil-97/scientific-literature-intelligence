"""Custom exception hierarchy for scientific text embedding generation."""


class EmbeddingError(Exception):
    """Base exception for all embedding-related failures."""

    error_code = "EMBEDDING_ERROR"

    def __init__(
        self,
        message: str,
        document_id: str | None = None,
    ) -> None:
        super().__init__(message)

        self.message = message
        self.document_id = document_id

    def to_dict(self) -> dict[str, str | None]:
        """Convert the exception into a structured dictionary."""

        return {
            "error_code": self.error_code,
            "message": self.message,
            "document_id": self.document_id,
        }


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when embedding configuration is invalid."""

    error_code = "EMBEDDING_CONFIGURATION_ERROR"


class EmbeddingInputError(EmbeddingError):
    """Raised when embedding input data is invalid."""

    error_code = "EMBEDDING_INPUT_ERROR"


class EmbeddingInputSizeError(EmbeddingInputError):
    """Raised when embedding input exceeds supported size."""

    error_code = "EMBEDDING_INPUT_SIZE_ERROR"


class EmbeddingGenerationError(EmbeddingError):
    """Raised when embedding generation fails."""

    error_code = "EMBEDDING_GENERATION_ERROR"


class EmbeddingProviderError(EmbeddingGenerationError):
    """Raised when an embedding provider encounters an error."""

    error_code = "EMBEDDING_PROVIDER_ERROR"


class EmbeddingAuthenticationError(EmbeddingProviderError):
    """Raised when provider authentication fails."""

    error_code = "EMBEDDING_AUTHENTICATION_ERROR"


class EmbeddingRateLimitError(EmbeddingProviderError):
    """Raised when the embedding provider throttles requests."""

    error_code = "EMBEDDING_RATE_LIMIT_ERROR"


class EmbeddingTimeoutError(EmbeddingProviderError):
    """Raised when an embedding provider request times out."""

    error_code = "EMBEDDING_TIMEOUT_ERROR"


class EmbeddingResponseError(EmbeddingGenerationError):
    """Raised when the provider returns an invalid response."""

    error_code = "EMBEDDING_RESPONSE_ERROR"


class EmbeddingDimensionError(EmbeddingResponseError):
    """Raised when generated vector dimensions are incorrect."""

    error_code = "EMBEDDING_DIMENSION_ERROR"


class EmbeddingBatchError(EmbeddingGenerationError):
    """Raised when batch embedding generation fails."""

    error_code = "EMBEDDING_BATCH_ERROR"
