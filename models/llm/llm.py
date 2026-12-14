import json
import logging
import re
from collections.abc import Generator
from urllib.parse import urlsplit

from dify_plugin import OAICompatLargeLanguageModel
from dify_plugin.entities.model.llm import LLMResult
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    PromptMessage,
    PromptMessageTool,
)
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)
from requests import Response

logger = logging.getLogger(__name__)

PLUGIN_VERSION = "0.0.1"
DEFAULT_BASE_URL = "https://api.sarvam.ai/v2"
USER_AGENT = f"dify-sarvam-plugin/{PLUGIN_VERSION}"
_THINK_OPEN = "<think>\n"
_THINK_CLOSE = "\n</think>"
# The SDK raises a bare InvokeError for every non-200 chat response, with this message.
_STATUS_IN_MESSAGE = re.compile(r"API request failed with status code (\d{3})")


class InvalidEndpointError(ValueError):
    """The API Base URL is not an https://*.sarvam.ai URL."""


def resolve_base_url(credentials: dict) -> str:
    """Return the API Base URL, allowing only https URLs on sarvam.ai hosts.

    The API key is sent to this URL, and the manifest only declares api.sarvam.ai,
    so any other host (or userinfo, or plain http) is refused.
    """
    url = (credentials.get("endpoint_url") or "").strip() or DEFAULT_BASE_URL
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if (
        parts.scheme != "https"
        or parts.username is not None
        or parts.password is not None
        or not (host == "sarvam.ai" or host.endswith(".sarvam.ai"))
    ):
        raise InvalidEndpointError(
            f"API Base URL must be an https://*.sarvam.ai URL, got {url!r}"
        )
    return url.rstrip("/")


def typed_invoke_error(error: InvokeError) -> InvokeError:
    """Turn the SDK's bare InvokeError into the typed error for its HTTP status."""
    if type(error) is not InvokeError:
        return error
    message = str(error)
    match = _STATUS_IN_MESSAGE.search(message)
    if not match:
        return error
    status = int(match.group(1))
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
        try:
            self._prepare_credentials(credentials)
        except InvalidEndpointError as ex:
            raise CredentialsValidateFailedError(str(ex)) from ex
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
            InvokeAuthorizationError,
            InvokeRateLimitError,
            InvokeServerUnavailableError,
            InvokeBadRequestError,
        ):
            mapping.setdefault(error_type, []).insert(0, error_type)
        mapping[InvokeBadRequestError].append(InvalidEndpointError)
        return mapping

    @staticmethod
    def _prepare_credentials(credentials: dict) -> None:
        credentials["endpoint_url"] = resolve_base_url(credentials)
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
