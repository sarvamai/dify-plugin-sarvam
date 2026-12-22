"""Shared helpers for Sarvam's speech APIs (Bulbul text-to-speech and Saaras speech-to-text)."""

from typing import NoReturn

import requests
from dify_plugin.errors.model import (
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)

from .llm.llm import USER_AGENT

REQUEST_TIMEOUT = (10, 120)
API_ROOT = "https://api.sarvam.ai"


class _SarvamSpeechMixin:
    """Base URL, headers and error mapping shared by the TTS and STT models.

    The speech APIs live at the host root (https://api.sarvam.ai/text-to-speech).
    """

    @staticmethod
    def _api_root(credentials: dict) -> str:
        del credentials
        return API_ROOT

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
        _SarvamSpeechMixin._raise_api_error(response.status_code, message)

    @staticmethod
    def _raise_api_error(status: int, message: str) -> NoReturn:
        message = f"Sarvam API error {status}: {message}"
        if status == 408:
            raise InvokeConnectionError(message)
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
            InvokeConnectionError: [
                InvokeConnectionError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ],
            InvokeServerUnavailableError: [InvokeServerUnavailableError],
            InvokeRateLimitError: [InvokeRateLimitError],
            InvokeAuthorizationError: [InvokeAuthorizationError],
            InvokeBadRequestError: [InvokeBadRequestError, KeyError, ValueError],
        }
