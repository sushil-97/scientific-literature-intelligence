"""Automated tests for the Amazon Bedrock embedding provider."""

import json
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import (
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    PartialCredentialsError,
    ReadTimeoutError,
)

from src.embeddings.bedrock_provider import BedrockEmbeddingProvider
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
)


@pytest.fixture
def settings():
    """Create controlled embedding configuration."""

    return EmbeddingSettings(
        _env_file=None,
        provider="bedrock",
        model_id="amazon.titan-embed-text-v2:0",
        dimensions=256,
        normalize=True,
        batch_size=2,
        max_input_characters=1000,
        connect_timeout_seconds=10,
        read_timeout_seconds=60,
    )


@pytest.fixture
def mock_client():
    """Create a mocked AWS Bedrock runtime client."""

    client = MagicMock()

    def invoke_model(**kwargs):
        response = {
            "embedding": [0.0625] * 256,
            "inputTextTokenCount": 12,
        }

        return {
            "body": BytesIO(
                json.dumps(response).encode("utf-8")
            )
        }

    client.invoke_model.side_effect = invoke_model

    return client


@pytest.fixture
def provider(settings, mock_client):
    """Create a provider without contacting AWS."""

    return BedrockEmbeddingProvider(
        settings=settings,
        client=mock_client,
    )


def set_response(mock_client, response):
    """Configure a fresh synthetic Bedrock response."""

    mock_client.invoke_model.side_effect = None

    mock_client.invoke_model.return_value = {
        "body": BytesIO(
            json.dumps(response).encode("utf-8")
        )
    }

# Provider initialization tests


def test_provider_initialization(
    provider,
    settings,
    mock_client,
):
    assert provider.settings == settings
    assert provider.client is mock_client


def test_provider_default_settings(mock_client):
    with patch(
        "src.embeddings.bedrock_provider.EmbeddingSettings"
    ) as mock_settings:
        provider = BedrockEmbeddingProvider(
            client=mock_client,
        )

        mock_settings.assert_called_once_with()
        assert provider.settings is mock_settings.return_value


def test_aws_client_initialization(settings):
    """Verify AWS session and Bedrock client configuration."""

    from types import SimpleNamespace

    aws_settings = SimpleNamespace(
        aws_region="ap-south-1",
        aws_profile=None,
    )

    with patch(
        "src.embeddings.bedrock_provider.get_settings",
        return_value=aws_settings,
    ):
        with patch("boto3.Session") as mock_session_factory:
            provider = BedrockEmbeddingProvider(
                settings=settings,
            )

    mock_session_factory.assert_called_once_with(
        profile_name=None,
        region_name="ap-south-1",
    )

    mock_session_factory.return_value.client.assert_called_once()

    args, kwargs = (
        mock_session_factory.return_value.client.call_args
    )

    assert args[0] == "bedrock-runtime"
    assert kwargs["config"].connect_timeout == 10
    assert kwargs["config"].read_timeout == 60

    assert provider.client is (
        mock_session_factory.return_value.client.return_value
    )


def test_aws_named_profile_selection(settings):
    """Verify named AWS profile selection."""

    from types import SimpleNamespace

    aws_settings = SimpleNamespace(
        aws_region="ap-south-1",
        aws_profile="scientific-research",
    )

    with patch(
        "src.embeddings.bedrock_provider.get_settings",
        return_value=aws_settings,
    ):
        with patch("boto3.Session") as mock_session_factory:
            BedrockEmbeddingProvider(settings=settings)

    mock_session_factory.assert_called_once_with(
        profile_name="scientific-research",
        region_name="ap-south-1",
    )


def test_aws_custom_region_selection(settings):
    """Verify custom AWS region selection."""

    from types import SimpleNamespace

    aws_settings = SimpleNamespace(
        aws_region="us-east-1",
        aws_profile=None,
    )

    with patch(
        "src.embeddings.bedrock_provider.get_settings",
        return_value=aws_settings,
    ):
        with patch("boto3.Session") as mock_session_factory:
            BedrockEmbeddingProvider(settings=settings)

    mock_session_factory.assert_called_once_with(
        profile_name=None,
        region_name="us-east-1",
    )


def test_aws_default_credentials_selection(settings):
    """Verify that no named profile is forced."""

    from types import SimpleNamespace

    aws_settings = SimpleNamespace(
        aws_region="ap-south-1",
        aws_profile=None,
    )

    with patch(
        "src.embeddings.bedrock_provider.get_settings",
        return_value=aws_settings,
    ):
        with patch("boto3.Session") as mock_session_factory:
            BedrockEmbeddingProvider(settings=settings)

    _, kwargs = mock_session_factory.call_args

    assert kwargs["profile_name"] is None



def test_aws_client_initialization_failure(settings):
    with patch(
        "boto3.Session",
        side_effect=RuntimeError("Client initialization failed"),
    ):
        with pytest.raises(
            EmbeddingProviderError,
            match="Unable to initialize AWS Bedrock client",
        ) as exc_info:
            BedrockEmbeddingProvider(settings=settings)

    assert isinstance(
        exc_info.value.__cause__,
        RuntimeError,
    )


# Single embedding tests


def test_successful_embedding(provider):
    request = EmbeddingRequest(
        text="Artificial intelligence improves cancer detection."
    )

    result = provider.embed(request)

    assert isinstance(result, EmbeddingResult)
    assert result.vector.dimensions == 256
    assert len(result.vector.values) == 256
    assert result.vector.values == [0.0625] * 256
    assert result.vector.provider == "aws_bedrock"
    assert result.vector.model_id == (
        "amazon.titan-embed-text-v2:0"
    )
    assert result.vector.normalized is True
    assert result.input_type == "document"
    assert result.input_token_count == 12
    assert result.duration_ms >= 0


def test_query_embedding(provider):
    request = EmbeddingRequest(
        text="How does AI improve cancer detection?",
        input_type="query",
    )

    result = provider.embed(request)

    assert result.input_type == "query"


def test_embedding_request_payload(provider, mock_client):
    request = EmbeddingRequest(
        text="Scientific research",
    )

    provider.embed(request)

    mock_client.invoke_model.assert_called_once()

    kwargs = mock_client.invoke_model.call_args.kwargs

    assert kwargs["modelId"] == (
        "amazon.titan-embed-text-v2:0"
    )
    assert kwargs["contentType"] == "application/json"
    assert kwargs["accept"] == "application/json"

    payload = json.loads(kwargs["body"])

    assert payload == {
        "inputText": "Scientific research",
        "dimensions": 256,
        "normalize": True,
    }


def test_normalization_disabled(settings, mock_client):
    settings = settings.model_copy(
        update={"normalize": False}
    )

    provider = BedrockEmbeddingProvider(
        settings=settings,
        client=mock_client,
    )

    result = provider.embed(
        EmbeddingRequest(text="Scientific research")
    )

    payload = json.loads(
        mock_client.invoke_model.call_args.kwargs["body"]
    )

    assert payload["normalize"] is False
    assert result.vector.normalized is False


def test_missing_token_count(provider, mock_client):
    set_response(
        mock_client,
        {"embedding": [0.0625] * 256},
    )

    result = provider.embed(
        EmbeddingRequest(text="Scientific research")
    )

    assert result.input_token_count is None


# Input validation tests


def test_input_exceeds_character_limit(
    provider,
    mock_client,
):
    request = EmbeddingRequest(
        text="A" * 1001,
    )

    with pytest.raises(EmbeddingInputSizeError):
        provider.embed(request)

    mock_client.invoke_model.assert_not_called()


def test_input_at_character_limit(provider, mock_client):
    request = EmbeddingRequest(
        text="A" * 1000,
    )

    result = provider.embed(request)

    assert isinstance(result, EmbeddingResult)
    mock_client.invoke_model.assert_called_once()


@pytest.mark.parametrize("text", ["", " ", "\n", "\t"])
def test_defensive_empty_input_validation(
    provider,
    mock_client,
    text,
):
    request = EmbeddingRequest.model_construct(
        text=text,
        input_type="document",
        normalize=True,
    )

    with pytest.raises(EmbeddingInputError):
        provider.embed(request)

    mock_client.invoke_model.assert_not_called()


# Invalid response tests


def test_missing_embedding_field(provider, mock_client):
    set_response(
        mock_client,
        {"inputTextTokenCount": 12},
    )

    with pytest.raises(EmbeddingResponseError):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )


@pytest.mark.parametrize(
    "embedding",
    [
        None,
        "invalid-vector",
        123,
        {"value": 0.1},
    ],
)
def test_invalid_embedding_response_type(
    provider,
    mock_client,
    embedding,
):
    set_response(
        mock_client,
        {"embedding": embedding},
    )

    with pytest.raises(EmbeddingResponseError):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )


@pytest.mark.parametrize(
    "embedding",
    [
        [],
        [0.1] * 128,
        [0.1] * 512,
        [0.0] * 256,
        [float("nan")] + [0.1] * 255,
        [float("inf")] + [0.1] * 255,
        ["invalid"] * 256,
    ],
)
def test_invalid_embedding_vectors(
    provider,
    mock_client,
    embedding,
):
    set_response(
        mock_client,
        {"embedding": embedding},
    )

    with pytest.raises(EmbeddingResponseError):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )


def test_invalid_json_response(provider, mock_client):
    mock_client.invoke_model.side_effect = None

    mock_client.invoke_model.return_value = {
        "body": BytesIO(b"invalid-json")
    }

    with pytest.raises(EmbeddingResponseError):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )


def test_missing_response_body(provider, mock_client):
    mock_client.invoke_model.side_effect = None
    mock_client.invoke_model.return_value = {}

    with pytest.raises(EmbeddingResponseError):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )


def test_response_body_read_failure(
    provider,
    mock_client,
):
    body = MagicMock()

    body.read.side_effect = RuntimeError(
        "Unable to read response"
    )

    mock_client.invoke_model.side_effect = None
    mock_client.invoke_model.return_value = {
        "body": body,
    }

    with pytest.raises(EmbeddingResponseError) as exc_info:
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert isinstance(
        exc_info.value.__cause__,
        RuntimeError,
    )


# AWS error translation tests


@pytest.mark.parametrize(
    "error_code,expected_exception",
    [
        (
            "AccessDeniedException",
            EmbeddingAuthenticationError,
        ),
        (
            "UnrecognizedClientException",
            EmbeddingAuthenticationError,
        ),
        (
            "InvalidSignatureException",
            EmbeddingAuthenticationError,
        ),
        (
            "ThrottlingException",
            EmbeddingRateLimitError,
        ),
        (
            "TooManyRequestsException",
            EmbeddingRateLimitError,
        ),
        (
            "ModelTimeoutException",
            EmbeddingTimeoutError,
        ),
        (
            "ServiceUnavailableException",
            EmbeddingTimeoutError,
        ),
        (
            "InternalServerException",
            EmbeddingProviderError,
        ),
        (
            "UnknownException",
            EmbeddingProviderError,
        ),
    ],
)
def test_aws_error_translation(
    provider,
    mock_client,
    error_code,
    expected_exception,
):
    original_error = ClientError(
        {
            "Error": {
                "Code": error_code,
                "Message": "Simulated AWS failure",
            }
        },
        "InvokeModel",
    )

    mock_client.invoke_model.side_effect = original_error

    with pytest.raises(expected_exception) as exc_info:
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert type(exc_info.value) is expected_exception
    assert exc_info.value.__cause__ is original_error


def test_unexpected_provider_failure(
    provider,
    mock_client,
):
    original_error = RuntimeError(
        "Unexpected provider failure"
    )

    mock_client.invoke_model.side_effect = original_error

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert exc_info.value.__cause__ is original_error


# Batch processing tests


def test_empty_embedding_batch(provider, mock_client):
    assert provider.embed_batch([]) == []

    mock_client.invoke_model.assert_not_called()


def test_single_item_embedding_batch(
    provider,
    mock_client,
):
    results = provider.embed_batch(
        [EmbeddingRequest(text="Scientific research")]
    )

    assert len(results) == 1
    assert mock_client.invoke_model.call_count == 1


def test_multiple_embedding_batches(
    provider,
    mock_client,
):
    requests = [
        EmbeddingRequest(text=f"Scientific paper {index}")
        for index in range(5)
    ]

    results = provider.embed_batch(requests)

    assert len(results) == 5
    assert mock_client.invoke_model.call_count == 5

    assert all(
        isinstance(result, EmbeddingResult)
        for result in results
    )


def test_batch_preserves_input_order(
    provider,
    mock_client,
):
    texts = [
        "First scientific paper",
        "Second scientific paper",
        "Third scientific paper",
    ]

    requests = [
        EmbeddingRequest(text=text)
        for text in texts
    ]

    provider.embed_batch(requests)

    submitted_texts = [
        json.loads(call.kwargs["body"])["inputText"]
        for call in mock_client.invoke_model.call_args_list
    ]

    assert submitted_texts == texts


def test_batch_preserves_input_types(provider):
    requests = [
        EmbeddingRequest(
            text="Scientific paper",
            input_type="document",
        ),
        EmbeddingRequest(
            text="Scientific question",
            input_type="query",
        ),
    ]

    results = provider.embed_batch(requests)

    assert results[0].input_type == "document"
    assert results[1].input_type == "query"


def test_batch_stops_after_failure(
    provider,
    mock_client,
):
    mock_client.invoke_model.side_effect = RuntimeError(
        "Provider unavailable"
    )

    requests = [
        EmbeddingRequest(text="First paper"),
        EmbeddingRequest(text="Second paper"),
    ]

    with pytest.raises(EmbeddingProviderError):
        provider.embed_batch(requests)

    assert mock_client.invoke_model.call_count == 1


# Health check and resource cleanup tests


def test_provider_health_check(provider):
    assert provider.health_check() is True


def test_provider_without_initialized_client(provider):
    provider.client = None

    assert provider.health_check() is False


def test_provider_close(provider, mock_client):
    provider.close()

    mock_client.close.assert_called_once_with()


def test_provider_without_close_method(settings):
    provider = BedrockEmbeddingProvider(
        settings=settings,
        client=object(),
    )

    assert provider.close() is None


def test_provider_with_non_callable_close(
    provider,
    mock_client,
):
    mock_client.close = None

    assert provider.close() is None

# Dimension validation regression tests


@pytest.mark.parametrize(
    "received_dimensions",
    [0, 128, 255, 257, 512, 1024],
)
def test_embedding_dimension_mismatch(
    provider,
    mock_client,
    received_dimensions,
):
    """Reject vectors with incorrect dimensions."""

    set_response(
        mock_client,
        {
            "embedding": [0.1] * received_dimensions,
            "inputTextTokenCount": 12,
        },
    )

    with pytest.raises(EmbeddingDimensionError) as exc_info:
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert type(exc_info.value) is EmbeddingDimensionError
    assert "expected 256" in str(exc_info.value)
    assert f"received {received_dimensions}" in str(
        exc_info.value
    )

    assert exc_info.value.error_code == (
        "EMBEDDING_DIMENSION_ERROR"
    )


@pytest.mark.parametrize("dimensions", [256, 512, 1024])
def test_supported_embedding_dimensions(
    settings,
    mock_client,
    dimensions,
):
    """Accept vectors matching supported configured dimensions."""

    settings = settings.model_copy(
        update={"dimensions": dimensions}
    )

    provider = BedrockEmbeddingProvider(
        settings=settings,
        client=mock_client,
    )

    set_response(
        mock_client,
        {
            "embedding": [1.0 / dimensions**0.5] * dimensions,
            "inputTextTokenCount": 12,
        },
    )

    result = provider.embed(
        EmbeddingRequest(text="Scientific research")
    )

    assert result.vector.dimensions == dimensions
    assert len(result.vector.values) == dimensions

    payload = json.loads(
        mock_client.invoke_model.call_args.kwargs["body"]
    )

    assert payload["dimensions"] == dimensions


def test_dimension_error_remains_response_error(
    provider,
    mock_client,
):
    """Preserve compatibility with parent exception handling."""

    set_response(
        mock_client,
        {"embedding": [0.1] * 128},
    )

    with pytest.raises(EmbeddingResponseError) as exc_info:
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert isinstance(
        exc_info.value,
        EmbeddingDimensionError,
    )

# Normalization consistency regression tests


@pytest.mark.parametrize(
    "provider_default,request_preference,expected",
    [
        (True, None, True),
        (False, None, False),
        (True, True, True),
        (True, False, False),
        (False, True, True),
        (False, False, False),
    ],
)
def test_normalization_configuration_precedence(
    settings,
    mock_client,
    provider_default,
    request_preference,
    expected,
):
    """Verify request preferences override provider defaults."""

    settings = settings.model_copy(
        update={"normalize": provider_default}
    )

    provider = BedrockEmbeddingProvider(
        settings=settings,
        client=mock_client,
    )

    request = EmbeddingRequest(
        text="Scientific research",
        normalize=request_preference,
    )

    result = provider.embed(request)

    payload = json.loads(
        mock_client.invoke_model.call_args.kwargs["body"]
    )

    assert payload["normalize"] is expected
    assert result.vector.normalized is expected
    assert provider.settings.normalize is provider_default


def test_default_request_inherits_normalization(
    provider,
    mock_client,
):
    """Verify omitted normalization inherits provider settings."""

    request = EmbeddingRequest(
        text="Scientific research"
    )

    assert request.normalize is None

    result = provider.embed(request)

    payload = json.loads(
        mock_client.invoke_model.call_args.kwargs["body"]
    )

    assert payload["normalize"] is provider.settings.normalize
    assert result.vector.normalized is provider.settings.normalize


def test_batch_normalization_preferences(
    provider,
    mock_client,
):
    """Verify independent normalization preferences in a batch."""

    requests = [
        EmbeddingRequest(
            text="First scientific paper",
            normalize=True,
        ),
        EmbeddingRequest(
            text="Second scientific paper",
            normalize=False,
        ),
        EmbeddingRequest(
            text="Scientific research question",
            input_type="query",
        ),
    ]

    results = provider.embed_batch(requests)

    payloads = [
        json.loads(call.kwargs["body"])
        for call in mock_client.invoke_model.call_args_list
    ]

    expected = [
        True,
        False,
        provider.settings.normalize,
    ]

    assert len(results) == 3

    assert [
        payload["normalize"]
        for payload in payloads
    ] == expected

    assert [
        result.vector.normalized
        for result in results
    ] == expected


def test_normalization_override_does_not_modify_defaults(
    provider,
    mock_client,
):
    """Prevent one request from affecting subsequent requests."""

    first_result = provider.embed(
        EmbeddingRequest(
            text="First scientific paper",
            normalize=False,
        )
    )

    second_result = provider.embed(
        EmbeddingRequest(
            text="Second scientific paper",
        )
    )

    assert first_result.vector.normalized is False
    assert second_result.vector.normalized is True
    assert provider.settings.normalize is True

    payloads = [
        json.loads(call.kwargs["body"])
        for call in mock_client.invoke_model.call_args_list
    ]

    assert payloads[0]["normalize"] is False
    assert payloads[1]["normalize"] is True

# AWS network exception regression tests


@pytest.mark.parametrize(
    "aws_error,expected_exception",
    [
        (
            NoCredentialsError(),
            EmbeddingAuthenticationError,
        ),
        (
            PartialCredentialsError(
                provider="env",
                cred_var="AWS_SECRET_ACCESS_KEY",
            ),
            EmbeddingAuthenticationError,
        ),
        (
            ConnectTimeoutError(
                endpoint_url="https://bedrock.example.com"
            ),
            EmbeddingTimeoutError,
        ),
        (
            ReadTimeoutError(
                endpoint_url="https://bedrock.example.com"
            ),
            EmbeddingTimeoutError,
        ),
        (
            EndpointConnectionError(
                endpoint_url="https://bedrock.example.com"
            ),
            EmbeddingProviderError,
        ),
    ],
)
def test_aws_network_exception_translation(
    provider,
    mock_client,
    aws_error,
    expected_exception,
):
    """Verify AWS network failures are correctly classified."""

    mock_client.invoke_model.side_effect = aws_error

    with pytest.raises(expected_exception) as exc_info:
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert type(exc_info.value) is expected_exception
    assert exc_info.value.__cause__ is aws_error
    mock_client.invoke_model.assert_called_once()


@pytest.mark.parametrize(
    "error_code",
    [
        "ExpiredTokenException",
        "ExpiredToken",
        "InvalidClientTokenId",
    ],
)
def test_expired_or_invalid_aws_credentials(
    provider,
    mock_client,
    error_code,
):
    """Verify expired and invalid credentials are classified."""

    aws_error = ClientError(
        {
            "Error": {
                "Code": error_code,
                "Message": "Invalid or expired credentials",
            }
        },
        "InvokeModel",
    )

    mock_client.invoke_model.side_effect = aws_error

    with pytest.raises(
        EmbeddingAuthenticationError
    ) as exc_info:
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert exc_info.value.__cause__ is aws_error
    assert (
        exc_info.value.error_code
        == "EMBEDDING_AUTHENTICATION_ERROR"
    )


def test_bedrock_validation_exception(
    provider,
    mock_client,
):
    """Verify invalid Bedrock requests become input errors."""

    aws_error = ClientError(
        {
            "Error": {
                "Code": "ValidationException",
                "Message": "Invalid model input",
            }
        },
        "InvokeModel",
    )

    mock_client.invoke_model.side_effect = aws_error

    with pytest.raises(EmbeddingInputError) as exc_info:
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert type(exc_info.value) is EmbeddingInputError
    assert exc_info.value.__cause__ is aws_error
    assert (
        exc_info.value.error_code
        == "EMBEDDING_INPUT_ERROR"
    )


def test_provider_recovers_after_network_failure(
    provider,
    mock_client,
):
    """Verify a failed request does not corrupt the provider."""

    original_side_effect = mock_client.invoke_model.side_effect

    mock_client.invoke_model.side_effect = ReadTimeoutError(
        endpoint_url="https://bedrock.example.com"
    )

    with pytest.raises(EmbeddingTimeoutError):
        provider.embed(
            EmbeddingRequest(text="First scientific paper")
        )

    mock_client.invoke_model.side_effect = original_side_effect

    result = provider.embed(
        EmbeddingRequest(text="Second scientific paper")
    )

    assert result.vector.dimensions == provider.settings.dimensions
    assert provider.health_check() is True
    assert mock_client.invoke_model.call_count == 2

# Token count validation regression tests


@pytest.mark.parametrize(
    "token_count",
    [
        0,
        1,
        125,
        8192,
        None,
    ],
)
def test_valid_input_token_counts(
    provider,
    mock_client,
    token_count,
):
    """Verify valid token count metadata is accepted."""

    set_response(
        mock_client,
        {
            "embedding": [0.0625] * 256,
            "inputTextTokenCount": token_count,
        },
    )

    result = provider.embed(
        EmbeddingRequest(text="Scientific research")
    )

    assert result.input_token_count == token_count

    if token_count is not None:
        assert type(result.input_token_count) is int


@pytest.mark.parametrize(
    "token_count",
    [
        -1,
        -100,
        "125",
        "",
        12.5,
        125.0,
        True,
        False,
        [],
        [125],
        {},
        {"count": 125},
    ],
)
def test_invalid_input_token_counts(
    provider,
    mock_client,
    token_count,
):
    """Verify malformed token count metadata is rejected."""

    set_response(
        mock_client,
        {
            "embedding": [0.0625] * 256,
            "inputTextTokenCount": token_count,
        },
    )

    with pytest.raises(
        EmbeddingResponseError,
        match="invalid input token count",
    ) as exc_info:
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert (
        exc_info.value.error_code
        == "EMBEDDING_RESPONSE_ERROR"
    )


def test_provider_recovers_after_invalid_token_count(
    provider,
    mock_client,
):
    """Verify malformed metadata does not corrupt the provider."""

    set_response(
        mock_client,
        {
            "embedding": [0.0625] * 256,
            "inputTextTokenCount": -10,
        },
    )

    with pytest.raises(EmbeddingResponseError):
        provider.embed(
            EmbeddingRequest(text="First scientific paper")
        )

    set_response(
        mock_client,
        {
            "embedding": [0.0625] * 256,
            "inputTextTokenCount": 150,
        },
    )

    result = provider.embed(
        EmbeddingRequest(text="Second scientific paper")
    )

    assert result.input_token_count == 150
    assert result.vector.dimensions == 256
    assert mock_client.invoke_model.call_count == 2
    assert provider.health_check() is True


# AWS response stream cleanup regression tests


# AWS response stream cleanup regression tests


def test_response_stream_closed_after_successful_embedding(
    provider,
    mock_client,
):
    response_stream = BytesIO(
        json.dumps({
            "embedding": [0.0625] * 256,
            "inputTextTokenCount": 12,
        }).encode("utf-8")
    )

    mock_client.invoke_model.side_effect = None
    mock_client.invoke_model.return_value = {
        "body": response_stream,
    }

    result = provider.embed(
        EmbeddingRequest(text="Scientific research")
    )

    assert result.vector.dimensions == 256
    assert response_stream.closed is True


def test_response_stream_closed_after_invalid_json(
    provider,
    mock_client,
):
    response_stream = BytesIO(b"invalid-json")

    mock_client.invoke_model.side_effect = None
    mock_client.invoke_model.return_value = {
        "body": response_stream,
    }

    with pytest.raises(EmbeddingResponseError):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert response_stream.closed is True


def test_response_stream_closed_after_dimension_error(
    provider,
    mock_client,
):
    response_stream = BytesIO(
        json.dumps({
            "embedding": [0.1] * 128,
        }).encode("utf-8")
    )

    mock_client.invoke_model.side_effect = None
    mock_client.invoke_model.return_value = {
        "body": response_stream,
    }

    with pytest.raises(EmbeddingDimensionError):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert response_stream.closed is True


def test_response_stream_closed_after_token_validation_error(
    provider,
    mock_client,
):
    response_stream = BytesIO(
        json.dumps({
            "embedding": [0.0625] * 256,
            "inputTextTokenCount": -10,
        }).encode("utf-8")
    )

    mock_client.invoke_model.side_effect = None
    mock_client.invoke_model.return_value = {
        "body": response_stream,
    }

    with pytest.raises(EmbeddingResponseError):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )

    assert response_stream.closed is True


def test_response_stream_close_failure(
    provider,
    mock_client,
):
    class FailingCloseStream:
        def read(self):
            return json.dumps({
                "embedding": [0.0625] * 256,
                "inputTextTokenCount": 12,
            }).encode("utf-8")

        def close(self):
            raise RuntimeError("Stream cleanup failed")

    mock_client.invoke_model.side_effect = None
    mock_client.invoke_model.return_value = {
        "body": FailingCloseStream(),
    }

    with pytest.raises(EmbeddingResponseError):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )
# Bedrock provider lifecycle regression tests


def test_provider_initializes_open(provider):
    """Verify a newly created provider is open."""

    assert provider._closed is False
    assert provider.health_check() is True


def test_provider_close_marks_provider_closed(
    provider,
    mock_client,
):
    """Verify closing changes provider state."""

    provider.close()

    assert provider._closed is True
    assert provider.health_check() is False
    mock_client.close.assert_called_once()


def test_provider_close_is_idempotent(
    provider,
    mock_client,
):
    """Verify repeated closure does not repeat cleanup."""

    provider.close()
    provider.close()
    provider.close()

    mock_client.close.assert_called_once()
    assert provider._closed is True


def test_embedding_rejected_after_close(provider):
    """Prevent embedding operations after closure."""

    provider.close()

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding provider is closed",
    ):
        provider.embed(
            EmbeddingRequest(text="Scientific research")
        )


def test_batch_embedding_rejected_after_close(provider):
    """Prevent batch operations after closure."""

    provider.close()

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding provider is closed",
    ):
        provider.embed_batch(
            [EmbeddingRequest(text="Scientific research")]
        )


def test_health_check_false_without_client(provider):
    """Verify missing client is not considered operational."""

    provider.client = None

    assert provider.health_check() is False


def test_health_check_false_without_invoke_method(settings):
    """Verify clients without invocation support are rejected."""

    provider = BedrockEmbeddingProvider(
        settings=settings,
        client=object(),
    )

    assert provider.health_check() is False


def test_close_without_client_close_method(settings):
    """Verify cleanup works without an exposed close method."""

    provider = BedrockEmbeddingProvider(
        settings=settings,
        client=object(),
    )

    assert provider.close() is None
    assert provider._closed is True
    assert provider.health_check() is False


def test_provider_close_failure_preserves_closed_state(
    provider,
    mock_client,
):
    """Verify closed state remains set when cleanup fails."""

    mock_client.close.side_effect = RuntimeError(
        "Unable to close AWS client"
    )

    with pytest.raises(
        RuntimeError,
        match="Unable to close AWS client",
    ):
        provider.close()

    assert provider._closed is True
    assert provider.health_check() is False
