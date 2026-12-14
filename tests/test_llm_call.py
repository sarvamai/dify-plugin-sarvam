import json
from unittest.mock import patch

import pytest

from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    PromptMessageTool,
    UserPromptMessage,
)
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)
from models.llm.llm import SarvamLargeLanguageModel, USER_AGENT


class FakeResponse:
    def __init__(
        self,
        payload: dict | None = None,
        status_code: int = 200,
        content_type: str = "application/json",
        chunks: list[bytes] | None = None,
    ) -> None:
        self._payload = payload or {}
        self.status_code = status_code
        self.encoding = "utf-8"
        self.headers = {"Content-Type": content_type}
        self.text = json.dumps(self._payload)
        self._chunks = chunks or []

    def json(self) -> dict:
        return self._payload

    def iter_content(self, chunk_size: int = 512):
        del chunk_size
        yield from self._chunks

    def iter_lines(self, decode_unicode: bool = False, delimiter: str = "\n\n"):
        del decode_unicode
        for chunk in self._chunks:
            text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
            for line in text.split(delimiter):
                if line:
                    yield line

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def chat_payload(content: str = "OK", reasoning: str | None = None) -> dict:
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "sarvam-105b",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


def invoke(llm: SarvamLargeLanguageModel, **overrides):
    params = {
        "model": "sarvam-105b",
        "credentials": {"api_key": "test-key"},
        "prompt_messages": [UserPromptMessage(content="hi")],
        "model_parameters": {"max_tokens": 16},
        "stream": False,
    }
    params.update(overrides)
    return llm._invoke(**params)


def test_invoke_uses_v2_and_user_agent() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    with patch("requests.post", return_value=FakeResponse(chat_payload())) as post:
        result = invoke(llm)

    args, kwargs = post.call_args
    assert args[0] == "https://api.sarvam.ai/v2/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["headers"]["User-Agent"] == USER_AGENT
    body = json.loads(kwargs["data"])
    assert body["model"] == "sarvam-105b"
    assert body["max_tokens"] == 16
    assert body["stream"] is False
    assert result.message.content == "OK"


@pytest.mark.parametrize(
    "stored_endpoint",
    ["https://example.test/v2", "http://169.254.169.254/latest", "https://proxy.example.com/v1"],
)
def test_stored_endpoint_is_ignored(stored_endpoint: str) -> None:
    """An endpoint_url left in saved credentials never redirects the API key."""
    llm = SarvamLargeLanguageModel(model_schemas=[])
    credentials = {"api_key": "test-key", "endpoint_url": stored_endpoint}
    with patch("requests.post", return_value=FakeResponse(chat_payload())) as post:
        invoke(llm, credentials=credentials)
        llm.validate_credentials("sarvam-105b", dict(credentials))

    assert post.call_count == 2  # one from invoke, one from validate_credentials
    for call in post.call_args_list:
        assert call.args[0] == "https://api.sarvam.ai/v2/chat/completions"


def test_conversations_model_uses_v2() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    with patch("requests.post", return_value=FakeResponse(chat_payload())) as post:
        invoke(llm, model="sarvam-105b-conversations")

    args, _ = post.call_args
    assert args[0] == "https://api.sarvam.ai/v2/chat/completions"


def test_extra_headers_are_preserved() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    credentials = {"api_key": "test-key", "extra_headers": {"X-Test": "1"}}
    with patch("requests.post", return_value=FakeResponse(chat_payload())) as post:
        invoke(llm, credentials=credentials)

    _, kwargs = post.call_args
    assert kwargs["headers"]["X-Test"] == "1"
    assert kwargs["headers"]["User-Agent"] == USER_AGENT


def test_extra_headers_json_string_is_parsed() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    credentials = {"api_key": "test-key", "extra_headers": '{"X-Test": "1"}'}
    with patch("requests.post", return_value=FakeResponse(chat_payload())) as post:
        invoke(llm, credentials=credentials)

    _, kwargs = post.call_args
    assert kwargs["headers"]["X-Test"] == "1"
    assert kwargs["headers"]["User-Agent"] == USER_AGENT


def test_validate_credentials_uses_user_agent_and_64_tokens() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    payload = {"object": "chat.completion", "choices": [{"message": {"content": "OK"}}]}
    with patch("requests.post", return_value=FakeResponse(payload)) as post:
        llm.validate_credentials("sarvam-105b", {"api_key": "test-key"})

    args, kwargs = post.call_args
    assert args[0] == "https://api.sarvam.ai/v2/chat/completions"
    assert kwargs["headers"]["User-Agent"] == USER_AGENT
    assert kwargs["json"]["max_tokens"] == 64


def test_validate_credentials_403_raises() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    with patch("requests.post", return_value=FakeResponse({"error": "bad key"}, status_code=403)):
        with pytest.raises(CredentialsValidateFailedError):
            llm.validate_credentials("sarvam-105b", {"api_key": "bad"})


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, InvokeAuthorizationError),
        (403, InvokeAuthorizationError),
        (429, InvokeRateLimitError),
        (500, InvokeServerUnavailableError),
        (503, InvokeServerUnavailableError),
        (400, InvokeBadRequestError),
        (404, InvokeBadRequestError),
        (408, InvokeConnectionError),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_http_errors_are_typed(status: int, error_type: type[InvokeError], stream: bool) -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    with patch("requests.post", return_value=FakeResponse({"error": "x"}, status_code=status)):
        with pytest.raises(error_type) as caught:
            invoke(llm, stream=stream)
    assert type(caught.value) is error_type


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (403, InvokeAuthorizationError),
        (429, InvokeRateLimitError),
        (500, InvokeServerUnavailableError),
    ],
)
def test_public_invoke_keeps_typed_errors(status: int, error_type: type[InvokeError]) -> None:
    """Dify calls invoke(), which maps errors through _invoke_error_mapping."""
    llm = SarvamLargeLanguageModel(model_schemas=[])
    with patch("requests.post", return_value=FakeResponse({"error": "x"}, status_code=status)):
        with pytest.raises(error_type) as caught:
            list(llm.invoke(
                model="sarvam-105b",
                credentials={"api_key": "test-key", "mode": "chat"},
                prompt_messages=[UserPromptMessage(content="hi")],
                model_parameters={"max_tokens": 16},
                stream=False,
            ))
    assert type(caught.value) is error_type


def test_non_streaming_reasoning_is_wrapped() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    payload = chat_payload(content="OK", reasoning="think first")
    with patch("requests.post", return_value=FakeResponse(payload)):
        result = invoke(llm)

    assert result.message.content.startswith("<think>\nthink first\n</think>")
    assert result.message.content.endswith("OK")
    assert result.message.opaque_body["reasoning_content"] == "think first"


def test_streaming_reasoning_is_wrapped() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    chunks = [
        b'data: {"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"think"},"finish_reason":null}]}\n\n',
        b'data: {"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    response = FakeResponse(content_type="text/event-stream", chunks=chunks)
    with patch("requests.post", return_value=response):
        result = list(invoke(llm, stream=True))

    text = "".join(chunk.delta.message.content or "" for chunk in result)
    assert "<think>" in text
    assert "think" in text
    assert "OK" in text


def test_reasoning_text_is_identical_in_both_modes() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    reasoning = "check a < b && c > d"
    with patch("requests.post", return_value=FakeResponse(chat_payload(content="OK", reasoning=reasoning))):
        non_stream = invoke(llm).message.content
    chunks = [
        ('data: {"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":'
         + json.dumps(reasoning) + '},"finish_reason":null}]}\n\n').encode(),
        b'data: {"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    response = FakeResponse(content_type="text/event-stream", chunks=chunks)
    with patch("requests.post", return_value=response):
        streamed = "".join(chunk.delta.message.content or "" for chunk in invoke(llm, stream=True))

    assert non_stream == f"<think>\n{reasoning}\n</think>OK"
    assert streamed == non_stream


@pytest.mark.parametrize(
    ("model", "parameters", "expected_effort"),
    [
        ("qwen38-27b", {"response_format": "json_object"}, "none"),
        ("qwen38-27b", {"response_format": "json_schema", "json_schema": '{"type": "object"}'}, "none"),
        ("qwen38-27b", {"response_format": "json_object", "reasoning_effort": "none"}, "none"),
        ("qwen38-27b", {"response_format": "text"}, None),
        ("qwen38-27b", {}, None),
        ("glm5.3", {"response_format": "json_object"}, None),
    ],
)
def test_json_turns_qwen_reasoning_off(model: str, parameters: dict, expected_effort) -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    with patch("requests.post", return_value=FakeResponse(chat_payload(content="{}"))) as post:
        invoke(llm, model=model, model_parameters={"max_tokens": 16, **parameters})

    body = json.loads(post.call_args.kwargs["data"])
    assert body.get("reasoning_effort") == expected_effort


def test_tools_are_sent() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    tool = PromptMessageTool(
        name="ping",
        description="Ping",
        parameters={"type": "object", "properties": {}},
    )
    with patch("requests.post", return_value=FakeResponse(chat_payload())) as post:
        invoke(llm, tools=[tool])

    _, kwargs = post.call_args
    body = json.loads(kwargs["data"])
    assert body["tools"][0]["function"]["name"] == "ping"
    assert body["tool_choice"] == "auto"


def test_streamed_think_block_is_stripped_from_history() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    chunks = [
        b'data: {"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"step one"},"finish_reason":null}]}\n\n',
        b'data: {"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":" step two"},"finish_reason":null}]}\n\n',
        b'data: {"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Final answer"},"finish_reason":"stop"}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    response = FakeResponse(content_type="text/event-stream", chunks=chunks)
    with patch("requests.post", return_value=response):
        streamed = "".join(chunk.delta.message.content or "" for chunk in invoke(llm, stream=True))

    assert streamed.startswith("<think>\n")
    converted = llm._convert_prompt_message_to_dict(AssistantPromptMessage(content=streamed), {})
    assert converted["content"] == "Final answer"


def test_assistant_think_block_is_stripped() -> None:
    llm = SarvamLargeLanguageModel(model_schemas=[])
    message = AssistantPromptMessage(content="<think>\nreasoning\n</think>answer")
    converted = llm._convert_prompt_message_to_dict(message, {})
    assert converted["content"] == "answer"
