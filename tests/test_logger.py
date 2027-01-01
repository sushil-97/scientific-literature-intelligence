"""Unit tests for the structured logging framework."""

import json
import logging
from unittest.mock import patch

import pytest
import structlog

from src.config import Settings
from src.logger import configure_logging, get_logger


@pytest.fixture(autouse=True)
def reset_logging_configuration():
    """Reset Structlog configuration before and after each test."""

    structlog.reset_defaults()

    yield

    structlog.reset_defaults()


def test_development_logging_configuration():
    """Verify development logging uses a console renderer."""

    settings = Settings(
        _env_file=None,
        app_env="development",
        debug=False,
        log_level="INFO",
    )

    with patch("src.logger.get_settings", return_value=settings):
        configure_logging()

    config = structlog.get_config()

    assert isinstance(
        config["processors"][-1],
        structlog.dev.ConsoleRenderer,
    )


def test_production_logging_configuration():
    """Verify production logging uses a JSON renderer."""

    settings = Settings(
        _env_file=None,
        app_env="production",
        debug=False,
        log_level="INFO",
    )

    with patch("src.logger.get_settings", return_value=settings):
        configure_logging()

    config = structlog.get_config()

    assert isinstance(
        config["processors"][-1],
        structlog.processors.JSONRenderer,
    )


@pytest.mark.parametrize(
    "level",
    ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
)
def test_logging_level_configuration(level):
    """Verify configured log levels are passed to Python logging."""

    settings = Settings(
        _env_file=None,
        log_level=level,
    )

    with (
        patch("src.logger.get_settings", return_value=settings),
        patch("src.logger.logging.basicConfig") as mock_config,
    ):
        configure_logging()

    assert mock_config.call_args.kwargs["level"] == getattr(
        logging,
        level,
    )


def test_logger_creation():
    """Verify a structured logger can be created."""

    logger = get_logger("slis.test")

    assert logger is not None
    assert callable(logger.info)
    assert callable(logger.warning)
    assert callable(logger.error)


def test_structured_event_capture():
    """Verify structured event fields are preserved."""

    with structlog.testing.capture_logs() as captured:
        logger = get_logger("slis.ingestion")

        logger.info(
            "document_processed",
            document_id="paper_001",
            pages=12,
            chunks=48,
        )

    assert len(captured) == 1

    event = captured[0]

    assert event["event"] == "document_processed"
    assert event["document_id"] == "paper_001"
    assert event["pages"] == 12
    assert event["chunks"] == 48
    assert event["log_level"] == "info"


def test_production_json_output(caplog):
    """Verify production events contain valid structured JSON."""

    settings = Settings(
        _env_file=None,
        app_env="production",
        debug=False,
        log_level="INFO",
    )

    with patch("src.logger.get_settings", return_value=settings):
        configure_logging()

    with caplog.at_level(logging.INFO, logger="slis.production"):
        logger = get_logger("slis.production")

        logger.info(
            "retrieval_completed",
            retrieved_documents=5,
            duration_ms=125,
        )

    record = next(
        record
        for record in caplog.records
        if record.name == "slis.production"
    )

    event = json.loads(record.getMessage())

    assert event["event"] == "retrieval_completed"
    assert event["retrieved_documents"] == 5
    assert event["duration_ms"] == 125
    assert event["level"] == "info"
    assert event["logger"] == "slis.production"
    assert "timestamp" in event


def test_contextual_logging():
    """Verify bound context is included in structured events."""

    with structlog.testing.capture_logs() as captured:
        logger = get_logger("slis.context")

        logger = logger.bind(request_id="request_001")

        logger.info("request_started")

    assert captured[0]["request_id"] == "request_001"
    assert captured[0]["event"] == "request_started"
