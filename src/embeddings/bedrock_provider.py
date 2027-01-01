"""Amazon Bedrock embedding provider using Amazon Titan."""

import json
from time import perf_counter
from typing import Any

from botocore.config import Config
from botocore.exceptions import (
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    PartialCredentialsError,
    ReadTimeoutError,
)

from src.config import get_settings
from src.embeddings.base import BaseEmbeddingProvider
from src.embeddings.config import EmbeddingSettings
from src.embeddings.exceptions import (
    EmbeddingAuthenticationError,
    EmbeddingDimensionError,
    EmbeddingInputError,
    EmbeddingInputSizeError,
    EmbeddingProviderError,
    EmbeddingRateLimitError,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
)
from src.embeddings.models import (
    EmbeddingRequest,
    EmbeddingResult,
    EmbeddingVector,
)
from src.logger import get_logger

logger = get_logger(__name__)


class BedrockEmbeddingProvider(BaseEmbeddingProvider):
    """Generate scientific text embeddings through AWS Bedrock."""

    def __init__(
        self,
        settings: EmbeddingSettings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or EmbeddingSettings()

        if client is None:
            try:
                import boto3

                aws_settings = get_settings()

                session = boto3.Session(
                    profile_name=aws_settings.aws_profile,
                    region_name=aws_settings.aws_region,
                )

                self.client = session.client(
                    "bedrock-runtime",
                    config=Config(
                        connect_timeout=(
                            self.settings.connect_timeout_seconds
                        ),
                        read_timeout=(
                            self.settings.read_timeout_seconds
                        ),
                        retries={
                            "max_attempts": 1,
                            "mode": "standard",
                        },
                    ),
                )

            except Exception as exc:
                raise EmbeddingProviderError(
                    "Unable to initialize AWS Bedrock client"
                ) from exc

        else:
            self.client = client
            self._closed = False

    def _ensure_open(self) -> None:
        """Prevent operations after provider closure."""

        if self._closed:
            raise EmbeddingProviderError(
                "Embedding provider is closed"
            )
        
    def embed(
        self,
        request: EmbeddingRequest,
    ) -> EmbeddingResult:
        """Generate one embedding through Amazon Titan."""
        
        self._ensure_open()
        start_time = perf_counter()

        text = request.text

        if len(text) > self.settings.max_input_characters:
            raise EmbeddingInputSizeError(
                "Embedding input exceeds the configured character limit"
            )

        if not text.strip():
            raise EmbeddingInputError(
                "Embedding input must not be empty"
            )

        normalize = (
            self.settings.normalize
            if request.normalize is None
            else request.normalize
        )

        payload = {
            "inputText": text,
            "dimensions": self.settings.dimensions,
            "normalize": normalize,
        }

        logger.info(
            "bedrock_embedding_started",
            model_id=self.settings.model_id,
            input_type=request.input_type,
            input_characters=len(text),
        )

        try:
            response = self.client.invoke_model(
                modelId=self.settings.model_id,
                body=json.dumps(payload),
                contentType="application/json",
                accept="application/json",
            )

        except Exception as exc:
            self._raise_provider_exception(exc)

        try:
            response_stream = response["body"]

            try:
                response_body = response_stream.read()
                response_data = json.loads(response_body)

                embedding_values = response_data["embedding"]

                if not isinstance(embedding_values, list):
                    raise ValueError("Embedding must be a list")

                if len(embedding_values) != self.settings.dimensions:
                    raise EmbeddingDimensionError(
                        "Generated embedding dimensions do not match "
                        f"configuration: expected "
                        f"{self.settings.dimensions}, "
                        f"received {len(embedding_values)}"
                    )

                vector = EmbeddingVector(
                    values=embedding_values,
                    dimensions=self.settings.dimensions,
                    model_id=self.settings.model_id,
                    provider="aws_bedrock",
                    normalized=normalize,
                )

                input_token_count = response_data.get(
                    "inputTextTokenCount"
                )

                if input_token_count is not None:
                    if (
                        type(input_token_count) is not int
                        or input_token_count < 0
                    ):
                        raise EmbeddingResponseError(
                            "AWS Bedrock returned an invalid "
                            "input token count"
                        )

            finally:
                close_method = getattr(
                    response_stream,
                    "close",
                    None,
                )

                if callable(close_method):
                    close_method()

        except EmbeddingDimensionError:
            raise

        except EmbeddingResponseError:
            raise

        except Exception as exc:
            raise EmbeddingResponseError(
                "AWS Bedrock returned an invalid embedding response"
            ) from exc

        duration_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        input_token_count = response_data.get(
            "inputTextTokenCount"
        )

        if input_token_count is not None:
            if (
                type(input_token_count) is not int
                or input_token_count < 0
            ):
                raise EmbeddingResponseError(
                    "AWS Bedrock returned an invalid input token count"
                )


        result = EmbeddingResult(
            vector=vector,
            input_type=request.input_type,
            input_token_count=input_token_count,
            duration_ms=duration_ms,
        )

        logger.info(
            "bedrock_embedding_completed",
            model_id=self.settings.model_id,
            dimensions=vector.dimensions,
            input_token_count=input_token_count,
            duration_ms=duration_ms,
        )

        return result
        
    def embed_batch(
        self,
        requests: list[EmbeddingRequest],
    ) -> list[EmbeddingResult]:
        """Generate embeddings for multiple text inputs."""
        self._ensure_open()
        results: list[EmbeddingResult] = []

        for start in range(
            0,
            len(requests),
            self.settings.batch_size,
        ):
            batch = requests[
                start:start + self.settings.batch_size
            ]

            for request in batch:
                results.append(self.embed(request))

        return results

    def health_check(self) -> bool:
        """Check whether the embedding provider is operational."""

        if self._closed or self.client is None:
            return False

        return callable(
            getattr(self.client, "invoke_model", None)
        )

    def close(self) -> None:
        """Release provider resources safely and idempotently."""

        if self._closed:
            return

        self._closed = True

        close_method = getattr(
            self.client,
            "close",
            None,
        )

        if callable(close_method):
            close_method()

    @staticmethod
    def _raise_provider_exception(exc: Exception) -> None:
        """Translate AWS SDK failures into domain-specific exceptions."""

        if isinstance(
            exc,
            (NoCredentialsError, PartialCredentialsError),
        ):
            raise EmbeddingAuthenticationError(
                "AWS credentials are missing or incomplete"
            ) from exc

        if isinstance(
            exc,
            (ConnectTimeoutError, ReadTimeoutError),
        ):
            raise EmbeddingTimeoutError(
                "AWS Bedrock network request timed out"
            ) from exc

        if isinstance(exc, EndpointConnectionError):
            raise EmbeddingProviderError(
                "Unable to connect to the AWS Bedrock endpoint"
            ) from exc

        error_response = getattr(exc, "response", {})
        error_details = error_response.get("Error", {})

        error_code = error_details.get("Code", "")

        if error_code in {
            "AccessDeniedException",
            "UnrecognizedClientException",
            "InvalidSignatureException",
            "ExpiredTokenException",
            "ExpiredToken",
            "InvalidClientTokenId",
        }:
            raise EmbeddingAuthenticationError(
                "AWS Bedrock authentication or authorization failed"
            ) from exc

        if error_code in {
            "ThrottlingException",
            "TooManyRequestsException",
        }:
            raise EmbeddingRateLimitError(
                "AWS Bedrock request was throttled"
            ) from exc

        if error_code in {
            "ModelTimeoutException",
            "ServiceUnavailableException",
        }:
            raise EmbeddingTimeoutError(
                "AWS Bedrock service timed out or is unavailable"
            ) from exc

        if error_code == "ValidationException":
            raise EmbeddingInputError(
                "AWS Bedrock rejected the embedding request"
            ) from exc

        raise EmbeddingProviderError(
            "AWS Bedrock embedding request failed"
        ) from exc
