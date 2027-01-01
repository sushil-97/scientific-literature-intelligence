"""Automated tests for embedding configuration settings."""

import pytest
from pydantic import ValidationError

from src.embeddings.config import EmbeddingSettings


@pytest.fixture(autouse=True)
def isolate_embedding_environment(monkeypatch):
    """Prevent external environment settings from affecting tests."""

    for field_name in EmbeddingSettings.model_fields:
        monkeypatch.delenv(
            f"EMBEDDING_{field_name.upper()}",
            raising=False,
        )
        monkeypatch.delenv(
            f"embedding_{field_name.lower()}",
            raising=False,
        )


@pytest.fixture
def settings():
    """Create embedding settings without loading a local .env file."""

    return EmbeddingSettings(_env_file=None)


# Default configuration tests


def test_default_provider(settings):
    assert settings.provider == "bedrock"


def test_default_model_id(settings):
    assert settings.model_id == "amazon.titan-embed-text-v2:0"


def test_default_dimensions(settings):
    assert settings.dimensions == 1024


def test_default_normalization(settings):
    assert settings.normalize is True


def test_default_max_input_characters(settings):
    assert settings.max_input_characters == 50000


def test_default_batch_size(settings):
    assert settings.batch_size == 10


def test_default_max_retries(settings):
    assert settings.max_retries == 3


def test_default_retry_delays(settings):
    assert settings.initial_retry_delay_seconds == 1.0
    assert settings.max_retry_delay_seconds == 30.0


def test_default_backoff_multiplier(settings):
    assert settings.retry_backoff_multiplier == 2.0


def test_default_timeouts(settings):
    assert settings.connect_timeout_seconds == 10
    assert settings.read_timeout_seconds == 60


# Provider and model configuration tests


@pytest.mark.parametrize(
    "provider",
    ["openai", "azure", "unknown", ""],
)
def test_unsupported_embedding_provider(provider):
    with pytest.raises(ValidationError):
        EmbeddingSettings(
            _env_file=None,
            provider=provider,
        )


@pytest.mark.parametrize(
    "model_id",
    ["", " ", "\n", "\t", " \n\t "],
)
def test_invalid_model_identifier(model_id):
    with pytest.raises(
        ValidationError,
        match="Embedding model identifier must not be empty",
    ):
        EmbeddingSettings(
            _env_file=None,
            model_id=model_id,
        )


def test_model_identifier_whitespace_normalization():
    settings = EmbeddingSettings(
        _env_file=None,
        model_id="  amazon.titan-embed-text-v2:0  ",
    )

    assert settings.model_id == "amazon.titan-embed-text-v2:0"


def test_custom_model_identifier():
    settings = EmbeddingSettings(
        _env_file=None,
        model_id="custom-embedding-model",
    )

    assert settings.model_id == "custom-embedding-model"


# Vector dimension tests


@pytest.mark.parametrize("dimensions", [256, 512, 1024])
def test_supported_embedding_dimensions(dimensions):
    settings = EmbeddingSettings(
        _env_file=None,
        dimensions=dimensions,
    )

    assert settings.dimensions == dimensions


@pytest.mark.parametrize(
    "dimensions",
    [0, -1, 128, 768, 2048],
)
def test_unsupported_embedding_dimensions(dimensions):
    with pytest.raises(ValidationError):
        EmbeddingSettings(
            _env_file=None,
            dimensions=dimensions,
        )


def test_disable_embedding_normalization():
    settings = EmbeddingSettings(
        _env_file=None,
        normalize=False,
    )

    assert settings.normalize is False


# Input size validation tests


@pytest.mark.parametrize(
    "max_characters",
    [1, 1000, 10000, 50000],
)
def test_valid_input_character_limits(max_characters):
    settings = EmbeddingSettings(
        _env_file=None,
        max_input_characters=max_characters,
    )

    assert settings.max_input_characters == max_characters


@pytest.mark.parametrize(
    "max_characters",
    [0, -1, 50001, 100000],
)
def test_invalid_input_character_limits(max_characters):
    with pytest.raises(ValidationError):
        EmbeddingSettings(
            _env_file=None,
            max_input_characters=max_characters,
        )


# Batch configuration tests


@pytest.mark.parametrize("batch_size", [1, 10, 50, 100])
def test_valid_batch_sizes(batch_size):
    settings = EmbeddingSettings(
        _env_file=None,
        batch_size=batch_size,
    )

    assert settings.batch_size == batch_size


@pytest.mark.parametrize("batch_size", [0, -1, 101, 1000])
def test_invalid_batch_sizes(batch_size):
    with pytest.raises(ValidationError):
        EmbeddingSettings(
            _env_file=None,
            batch_size=batch_size,
        )


# Retry configuration tests


@pytest.mark.parametrize("max_retries", [0, 1, 3, 5, 10])
def test_valid_retry_limits(max_retries):
    settings = EmbeddingSettings(
        _env_file=None,
        max_retries=max_retries,
    )

    assert settings.max_retries == max_retries


@pytest.mark.parametrize("max_retries", [-1, -10, 11, 100])
def test_invalid_retry_limits(max_retries):
    with pytest.raises(ValidationError):
        EmbeddingSettings(
            _env_file=None,
            max_retries=max_retries,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "initial_retry_delay_seconds",
        "max_retry_delay_seconds",
    ],
)
@pytest.mark.parametrize(
    "invalid_delay",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_retry_delays(field_name, invalid_delay):
    with pytest.raises(ValidationError):
        EmbeddingSettings(
            _env_file=None,
            **{field_name: invalid_delay},
        )


def test_valid_retry_delay_configuration():
    settings = EmbeddingSettings(
        _env_file=None,
        initial_retry_delay_seconds=2.0,
        max_retry_delay_seconds=20.0,
    )

    assert settings.initial_retry_delay_seconds == 2.0
    assert settings.max_retry_delay_seconds == 20.0


def test_equal_retry_delays():
    settings = EmbeddingSettings(
        _env_file=None,
        initial_retry_delay_seconds=5.0,
        max_retry_delay_seconds=5.0,
    )

    assert settings.initial_retry_delay_seconds == 5.0
    assert settings.max_retry_delay_seconds == 5.0


def test_inconsistent_retry_delay_configuration():
    with pytest.raises(
        ValidationError,
        match="Maximum retry delay must be greater than or equal",
    ):
        EmbeddingSettings(
            _env_file=None,
            initial_retry_delay_seconds=10.0,
            max_retry_delay_seconds=5.0,
        )


@pytest.mark.parametrize("multiplier", [1.1, 1.5, 2.0, 3.0])
def test_valid_backoff_multipliers(multiplier):
    settings = EmbeddingSettings(
        _env_file=None,
        retry_backoff_multiplier=multiplier,
    )

    assert settings.retry_backoff_multiplier == multiplier


@pytest.mark.parametrize(
    "multiplier",
    [
        -1.0,
        0.0,
        0.5,
        1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_backoff_multipliers(multiplier):
    with pytest.raises(ValidationError):
        EmbeddingSettings(
            _env_file=None,
            retry_backoff_multiplier=multiplier,
        )


# Timeout configuration tests


@pytest.mark.parametrize("timeout", [1, 10, 60, 120])
def test_valid_connection_timeouts(timeout):
    settings = EmbeddingSettings(
        _env_file=None,
        connect_timeout_seconds=timeout,
    )

    assert settings.connect_timeout_seconds == timeout


@pytest.mark.parametrize("timeout", [0, -1, 121, 300])
def test_invalid_connection_timeouts(timeout):
    with pytest.raises(ValidationError):
        EmbeddingSettings(
            _env_file=None,
            connect_timeout_seconds=timeout,
        )


@pytest.mark.parametrize("timeout", [1, 60, 120, 300])
def test_valid_read_timeouts(timeout):
    settings = EmbeddingSettings(
        _env_file=None,
        read_timeout_seconds=timeout,
    )

    assert settings.read_timeout_seconds == timeout


@pytest.mark.parametrize("timeout", [0, -1, 301, 1000])
def test_invalid_read_timeouts(timeout):
    with pytest.raises(ValidationError):
        EmbeddingSettings(
            _env_file=None,
            read_timeout_seconds=timeout,
        )


# Environment variable tests


def test_environment_variable_overrides(monkeypatch):
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "512")
    monkeypatch.setenv("EMBEDDING_NORMALIZE", "false")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "25")
    monkeypatch.setenv("EMBEDDING_MAX_RETRIES", "5")

    settings = EmbeddingSettings(_env_file=None)

    assert settings.dimensions == 512
    assert settings.normalize is False
    assert settings.batch_size == 25
    assert settings.max_retries == 5


def test_environment_model_identifier(monkeypatch):
    monkeypatch.setenv(
        "EMBEDDING_MODEL_ID",
        "custom-embedding-model",
    )

    settings = EmbeddingSettings(_env_file=None)

    assert settings.model_id == "custom-embedding-model"


def test_empty_environment_variable_ignored(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL_ID", "")

    settings = EmbeddingSettings(_env_file=None)

    assert settings.model_id == "amazon.titan-embed-text-v2:0"


def test_invalid_environment_configuration(monkeypatch):
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "0")

    with pytest.raises(ValidationError):
        EmbeddingSettings(_env_file=None)


def test_explicit_configuration_overrides_environment(monkeypatch):
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "25")

    settings = EmbeddingSettings(
        _env_file=None,
        batch_size=50,
    )

    assert settings.batch_size == 50


def test_dotenv_configuration(tmp_path):
    env_file = tmp_path / ".env"

    env_file.write_text(
        "EMBEDDING_DIMENSIONS=256\n"
        "EMBEDDING_BATCH_SIZE=20\n"
        "EMBEDDING_NORMALIZE=false\n"
        "UNRELATED_SETTING=ignored\n",
        encoding="utf-8",
    )

    settings = EmbeddingSettings(_env_file=env_file)

    assert settings.dimensions == 256
    assert settings.batch_size == 20
    assert settings.normalize is False


# Serialization tests


def test_embedding_configuration_serialization(settings):
    restored = EmbeddingSettings.model_validate_json(
        settings.model_dump_json()
    )

    assert restored == settings
