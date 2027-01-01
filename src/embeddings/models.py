"""Validated data models for scientific text embedding generation."""

from datetime import datetime, timezone
from math import isfinite
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class EmbeddingRequest(BaseModel):
    """Represent a request for text embedding generation."""

    text: str = Field(min_length=1)
    input_type: Literal["document", "query"] = "document"
    normalize: bool | None = None

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        """Reject empty or whitespace-only embedding inputs."""

        if not value.strip():
            raise ValueError("Embedding input text must not be empty")

        return value


class EmbeddingVector(BaseModel):
    """Represent a validated numerical embedding vector."""

    values: list[float] = Field(min_length=1)
    dimensions: int = Field(gt=0)
    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    normalized: bool = False

    @model_validator(mode="after")
    def validate_vector(self) -> "EmbeddingVector":
        """Validate vector dimensions and numerical values."""

        if len(self.values) != self.dimensions:
            raise ValueError(
                "Embedding vector length must match declared dimensions"
            )

        if not all(isfinite(value) for value in self.values):
            raise ValueError(
                "Embedding vector must contain only finite numerical values"
            )

        if not any(value != 0.0 for value in self.values):
            raise ValueError(
                "Embedding vector must not contain only zero values"
            )

        return self


class EmbeddingResult(BaseModel):
    """Represent the result of an embedding generation request."""

    vector: EmbeddingVector
    input_type: Literal["document", "query"]
    input_token_count: int | None = Field(default=None, ge=0)
    duration_ms: float = Field(ge=0, allow_inf_nan=False)

    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class DocumentEmbedding(BaseModel):
    """Associate an embedding vector with a scientific document chunk."""

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)

    start_page: int = Field(ge=1)
    end_page: int = Field(ge=1)

    vector: EmbeddingVector

    metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )

    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @model_validator(mode="after")
    def validate_document_embedding(self) -> "DocumentEmbedding":
        """Validate source text and page boundaries."""

        if not self.text.strip():
            raise ValueError("Document embedding text must not be empty")

        if self.end_page < self.start_page:
            raise ValueError(
                "end_page must be greater than or equal to start_page"
            )

        return self


class QueryEmbedding(BaseModel):
    """Associate a user query with its generated embedding vector."""

    query: str = Field(min_length=1)
    vector: EmbeddingVector

    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Reject empty or whitespace-only queries."""

        if not value.strip():
            raise ValueError("Query text must not be empty")

        return value
