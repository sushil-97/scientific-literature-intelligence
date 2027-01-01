"""Unit tests for centralized application configuration."""

import pytest
from pydantic import ValidationError

from src.config import Settings, get_settings


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    """Isolate tests from external application settings."""

    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)
        monkeypatch.delenv(field_name.lower(), raising=False)

    get_settings.cache_clear()

    yield

    get_settings.cache_clear()


def test_default_settings():
    """Verify default application configuration."""

    settings = Settings(_env_file=None)

    assert settings.app_name == "Scientific Literature Intelligence System"
    assert settings.app_version == "0.1.0"
    assert settings.app_env == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"


def test_default_aws_region():
    """Verify default AWS region."""

    settings = Settings(_env_file=None)

    assert settings.aws_region == "ap-south-1"


def test_default_chunk_configuration():
    """Verify default document-processing settings."""

    settings = Settings(_env_file=None)

    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 200


def test_valid_custom_chunk_configuration():
    """Accept valid custom chunk settings."""

    settings = Settings(
        _env_file=None,
        chunk_size=1500,
        chunk_overlap=300,
    )

    assert settings.chunk_size == 1500
    assert settings.chunk_overlap == 300


@pytest.mark.parametrize("chunk_size", [0, -100])
def test_invalid_chunk_size(chunk_size):
    """Reject non-positive chunk sizes."""

    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=chunk_size)


def test_negative_chunk_overlap():
    """Reject negative chunk overlap."""

    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_overlap=-1)


@pytest.mark.parametrize("overlap", [1000, 1200])
def test_invalid_chunk_overlap(overlap):
    """Reject overlap equal to or larger than chunk size."""

    with pytest.raises(
        ValidationError,
        match="chunk_overlap must be smaller than chunk_size",
    ):
        Settings(
            _env_file=None,
            chunk_size=1000,
            chunk_overlap=overlap,
        )


def test_production_debug_rejected():
    """Prevent debug mode in production."""

    with pytest.raises(
        ValidationError,
        match="Debug mode must be disabled in production",
    ):
        Settings(
            _env_file=None,
            app_env="production",
            debug=True,
        )


def test_production_configuration_valid():
    """Accept secure production configuration."""

    settings = Settings(
        _env_file=None,
        app_env="production",
        debug=False,
    )

    assert settings.app_env == "production"
    assert settings.debug is False


def test_invalid_application_environment():
    """Reject unsupported application environments."""

    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env="invalid")


def test_invalid_log_level():
    """Reject unsupported logging levels."""

    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="INVALID")


@pytest.mark.parametrize("port", [0, 65536, -1])
def test_invalid_api_port(port):
    """Reject invalid network port numbers."""

    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_port=port)


def test_invalid_retrieval_top_k():
    """Reject non-positive retrieval counts."""

    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_top_k=0)


def test_sensitive_credentials_masked():
    """Verify that credentials are masked."""

    settings = Settings(
        _env_file=None,
        neo4j_password="test-password",
        database_url="postgresql://user:password@localhost/db",
    )

    assert "test-password" not in repr(settings)
    assert "postgresql://" not in repr(settings)

    assert settings.neo4j_password.get_secret_value() == "test-password"


def test_environment_variable_override(monkeypatch):
    """Verify that environment variables override defaults."""

    monkeypatch.setenv("CHUNK_SIZE", "2000")
    monkeypatch.setenv("CHUNK_OVERLAP", "400")

    settings = Settings(_env_file=None)

    assert settings.chunk_size == 2000
    assert settings.chunk_overlap == 400


def test_settings_cache(monkeypatch, tmp_path):
    """Verify cached settings initialization."""

    monkeypatch.chdir(tmp_path)

    first_instance = get_settings()
    second_instance = get_settings()

    assert first_instance is second_instance
