"""Centralized application configuration for SLIS."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Load and validate application environment settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        env_ignore_empty=True,
    )

    # Application configuration
    app_name: str = "Scientific Literature Intelligence System"
    app_version: str = "0.1.0"
    app_env: Literal[
        "development", "testing", "production"
    ] = "development"
    debug: bool = False
    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"

    # AWS configuration
    aws_region: str = "ap-south-1"
    aws_profile: str | None = None

    # Amazon Bedrock
    bedrock_llm_model_id: str | None = None
    bedrock_embedding_model_id: str | None = None

    # Amazon S3
    s3_bucket_name: str | None = None

    # Amazon OpenSearch
    opensearch_endpoint: str | None = None
    opensearch_index: str = "scientific-literature"

    # Neo4j configuration
    neo4j_uri: str | None = None
    neo4j_username: str = "neo4j"
    neo4j_password: SecretStr | None = None

    # PostgreSQL configuration
    database_url: SecretStr | None = None

    # Document processing
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    # Retrieval configuration
    retrieval_top_k: int = Field(default=5, gt=0)

    # API configuration
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)

    @model_validator(mode="after")
    def validate_configuration(self) -> "Settings":
        """Validate configuration values that depend on each other."""

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size"
            )

        if self.app_env == "production" and self.debug:
            raise ValueError(
                "Debug mode must be disabled in production"
            )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached application settings instance."""

    return Settings()
