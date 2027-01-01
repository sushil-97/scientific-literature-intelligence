"""Configuration settings for scientific text embedding generation."""

from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EmbeddingSettings(BaseSettings):
    """Centralized configuration for embedding generation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="EMBEDDING_",
        env_ignore_empty=True,
        extra="ignore",
    )

    provider: Literal["bedrock"] = "bedrock"

    model_id: str = "amazon.titan-embed-text-v2:0"

    dimensions: Literal[256, 512, 1024] = 1024

    normalize: bool = True

    max_input_characters: int = Field(
        default=50000,
        gt=0,
        le=50000,
    )

    batch_size: int = Field(
        default=10,
        ge=1,
        le=100,
    )

    max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
    )

    initial_retry_delay_seconds: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
    )

    max_retry_delay_seconds: float = Field(
        default=30.0,
        gt=0,
        allow_inf_nan=False,
    )

    retry_backoff_multiplier: float = Field(
        default=2.0,
        gt=1.0,
        allow_inf_nan=False,
    )

    connect_timeout_seconds: int = Field(
        default=10,
        gt=0,
        le=120,
    )

    read_timeout_seconds: int = Field(
        default=60,
        gt=0,
        le=300,
    )

    @field_validator("dimensions", mode="before")
    @classmethod
    def parse_dimensions(cls, value: object) -> object:
        """Convert supported string dimensions into integers."""

        if isinstance(value, str):
            cleaned = value.strip()

            if cleaned in {"256", "512", "1024"}:
                return int(cleaned)

        return value
        
    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        """Reject empty embedding model identifiers."""

        if not value.strip():
            raise ValueError(
                "Embedding model identifier must not be empty"
            )

        return value.strip()

    @model_validator(mode="after")
    def validate_retry_configuration(self) -> "EmbeddingSettings":
        """Ensure retry delay settings are consistent."""

        if (
            self.max_retry_delay_seconds
            < self.initial_retry_delay_seconds
        ):
            raise ValueError(
                "Maximum retry delay must be greater than or equal "
                "to the initial retry delay"
            )

        return self
