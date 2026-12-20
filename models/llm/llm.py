import json
import logging
import re
from collections.abc import Generator

from dify_plugin import OAICompatLargeLanguageModel
from dify_plugin.entities.model.llm import LLMResult
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    PromptMessage,
    PromptMessageTool,
)
from dify_plugin.errors.model import (
    InvokeAuthorizationError,
    InvokeConnectionError,
    InvokeBadRequestError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)
from requests import Response

logger = logging.getLogger(__name__)

PLUGIN_VERSION = "0.0.2"
DEFAULT_BASE_URL = "https://api.sarvam.ai/v2"
USER_AGENT = f"dify-sarvam-plugin/{PLUGIN_VERSION}"
_THINK_OPEN = "<think>\n"
_THINK_CLOSE = "\n</think>"
# The SDK's private _generate raises a bare InvokeError for every non-200 chat response,
# with this message. tests/test_llm_call.py drives the real SDK path, so a change to that
# method or message shows up as failing tests when the lock is updated.
_STATUS_IN_MESSAGE = re.compile(r"API request failed with status code (\d{3})")


# With a JSON response format and reasoning on, these models can write the JSON into the
# reasoning trace and return an empty answer, so reasoning is turned off unless the user set it.
_JSON_NEEDS_REASONING_OFF = frozenset({"qwen38-27b"})
_JSON_RESPONSE_FORMATS = frozenset({"json_object", "json_schema"})


def typed_invoke_error(error: InvokeError) -> InvokeError:
    """Turn the SDK's bare InvokeError into the typed error for its HTTP status."""
    if type(error) is not InvokeError:
        return error
    message = str(error)
    match = _STATUS_IN_MESSAGE.search(message)
    if not match:
        return error
    status = int(match.group(1))
    if status == 408:
        return InvokeConnectionError(message)
    if status in (401, 403):
        return InvokeAuthorizationError(message)
    if status == 429:
        return InvokeRateLimitError(message)
    if status >= 500:
        return InvokeServerUnavailableError(message)
    if 400 <= status < 500:
        return InvokeBadRequestError(message)
    return error


class SarvamLargeLanguageModel(OAICompatLargeLanguageModel):
    def _invoke(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        model_parameters: dict,
        tools: list[PromptMessageTool] | None = None,
        stop: list[str] | None = None,
        stream: bool = True,
        user: str | None = None,
    ) -> LLMResult | Generator:
        self._prepare_credentials(credentials)
        if (
            model in _JSON_NEEDS_REASONING_OFF
            and model_parameters.get("response_format") in _JSON_RESPONSE_FORMATS
            and not model_parameters.get("reasoning_effort")
        ):
            model_parameters = {**model_parameters, "reasoning_effort": "none"}
        return super()._invoke(
            model=model,
            credentials=credentials,
            prompt_messages=prompt_messages,
            model_parameters=model_parameters,
            tools=tools,
            stop=stop,
            stream=stream,
            user=user,
        )

    def validate_credentials(self, model: str, credentials: dict) -> None:
        self._prepare_credentials(credentials)
        super().validate_credentials(model, credentials)

    def _generate(self, *args, **kwargs):
        try:
            return super()._generate(*args, **kwargs)
        except InvokeError as ex:
            typed = typed_invoke_error(ex)
            if typed is ex:
                raise
            raise typed from ex

    @property
    def _invoke_error_mapping(self) -> dict[type[InvokeError], list[type[Exception]]]:
        mapping = {key: list(value) for key, value in super()._invoke_error_mapping.items()}
        for error_type in (
            InvokeConnectionError,
            InvokeAuthorizationError,
            InvokeRateLimitError,
            InvokeServerUnavailableError,
            InvokeBadRequestError,
        ):
            mapping.setdefault(error_type, []).insert(0, error_type)
        return mapping

    @staticmethod
    def _prepare_credentials(credentials: dict) -> None:
        # Always api.sarvam.ai: there is no base URL setting, and a value left in stored
        # credentials is ignored so the API key only ever goes to Sarvam.
        credentials["endpoint_url"] = DEFAULT_BASE_URL
        credentials["mode"] = "chat"
        credentials["function_calling_type"] = "tool_call"
        credentials["stream_function_calling"] = "supported"
        # Reasoning tokens count against max_tokens, so a tiny validation
        # budget can produce an empty answer on sarvam-105b.
        credentials["validate_credentials_max_tokens"] = 64

        headers = credentials.get("extra_headers") or {}
        if isinstance(headers, str):
            try:
                headers = json.loads(headers)
            except json.JSONDecodeError:
                headers = {}
        if not isinstance(headers, dict):
            headers = {}
        headers["User-Agent"] = USER_AGENT
        credentials["extra_headers"] = headers

    def _handle_generate_response(
        self,
        model: str,
        credentials: dict,
        response: Response,
        prompt_messages: list[PromptMessage],
    ) -> LLMResult:
        result = super()._handle_generate_response(
            model=model,
            credentials=credentials,
            response=response,
            prompt_messages=prompt_messages,
        )
        message = response.json()["choices"][0].get("message", {})
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if not isinstance(reasoning, str) or not reasoning:
            return result

        result.message.opaque_body = {
            **(result.message.opaque_body or {}),
            "reasoning_content": reasoning,
        }
        result.message.content = (
            f"{_THINK_OPEN}{reasoning}{_THINK_CLOSE}"
            f"{result.message.content or ''}"
        )
        return result

    def _convert_prompt_message_to_dict(
        self,
        message: PromptMessage,
        credentials: dict | None = None,
    ) -> dict:
        message_dict = super()._convert_prompt_message_to_dict(message, credentials)
        if not isinstance(message, AssistantPromptMessage):
            return message_dict
        content = message.content
        if not isinstance(content, str) or not content.startswith(_THINK_OPEN):
            return message_dict
        end = content.find(_THINK_CLOSE)
        if end == -1:
            return message_dict
        message_dict["content"] = content[end + len(_THINK_CLOSE) :]
        return message_dict
