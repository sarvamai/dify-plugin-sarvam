"""Shared helpers for Sarvam's speech APIs (Bulbul text-to-speech and Saaras speech-to-text)."""

import re

import requests
from dify_plugin.errors.model import (
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)

from .llm.llm import USER_AGENT, resolve_base_url

REQUEST_TIMEOUT = (10, 120)
_VERSION_SUFFIX = re.compile(r"/v\d+$")


class _SarvamSpeechMixin:
    """Base URL, headers and error mapping shared by the TTS and STT models.

    The provider's API Base URL points at the chat API (https://api.sarvam.ai/v2).
    The speech APIs live at the host root (https://api.sarvam.ai/text-to-speech),
    so the version suffix is dropped here.
    """

    @staticmethod
    def _api_root(credentials: dict) -> str:
        return _VERSION_SUFFIX.sub("", resolve_base_url(credentials))

    @staticmethod
    def _headers(credentials: dict) -> dict:
        return {
            "api-subscription-key": credentials["api_key"],
            "User-Agent": USER_AGENT,
        }

    @staticmethod
    def _raise_for_status(response: requests.Response) -> None:
        if response.ok:
            return
        try:
            body = response.json()
            error = body.get("error") if isinstance(body, dict) else None
            message = (error.get("message") if isinstance(error, dict) else None) or response.text
        except ValueError:
            message = response.text
        message = f"Sarvam API error {response.status_code}: {message}"
        status = response.status_code
        if status in (401, 403):
            raise InvokeAuthorizationError(message)
        if status == 429:
            raise InvokeRateLimitError(message)
        if status >= 500:
            raise InvokeServerUnavailableError(message)
        raise InvokeBadRequestError(message)

    @property
    def _invoke_error_mapping(self) -> dict[type[InvokeError], list[type[Exception]]]:
        return {
            InvokeConnectionError: [requests.exceptions.ConnectionError, requests.exceptions.Timeout],
            InvokeServerUnavailableError: [InvokeServerUnavailableError],
            InvokeRateLimitError: [InvokeRateLimitError],
            InvokeAuthorizationError: [InvokeAuthorizationError],
            InvokeBadRequestError: [InvokeBadRequestError, KeyError, ValueError],
        }
