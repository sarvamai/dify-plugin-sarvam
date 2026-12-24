"""EmbeddingGemma 2 text embeddings through Sarvam's ``/v2/embeddings``.

The endpoint is OpenAI-compatible: it takes a list of strings and returns one
768-dimension, unit-length vector per input, in input order.

Note: Sarvam serves this model through Provisioned Throughput, so an account has
to be enabled for it. Without that, the API answers 404 and the model is not
usable — the error is surfaced as-is rather than hidden.
"""

import time
from decimal import Decimal

import requests
from dify_plugin import TextEmbeddingModel
from dify_plugin.entities.model import EmbeddingInputType
from dify_plugin.entities.model.text_embedding import EmbeddingUsage, TextEmbeddingResult
from dify_plugin.errors.model import CredentialsValidateFailedError, InvokeBadRequestError

from ..common_sarvam import API_ROOT, REQUEST_TIMEOUT, _SarvamSpeechMixin

EMBEDDINGS_PATH = "/v2/embeddings"


class SarvamTextEmbeddingModel(_SarvamSpeechMixin, TextEmbeddingModel):
    """EmbeddingGemma 2 on Sarvam, served from the v2 root."""

    def _invoke(
        self,
        model: str,
        credentials: dict,
        texts: list[str],
        user: str | None = None,
        input_type: EmbeddingInputType = EmbeddingInputType.DOCUMENT,
    ) -> TextEmbeddingResult:
        del user, input_type  # the API takes no user field and adds no task prefix
        if not texts:
            raise InvokeBadRequestError("Embedding input must contain at least one text")

        started = time.perf_counter()
        response = requests.post(
            f"{self._api_root(credentials)}{EMBEDDINGS_PATH}",
            headers={**self._headers(credentials), "Content-Type": "application/json"},
            json={
                "model": model,
                "input": texts,
                "encoding_format": "float",
            },
            timeout=REQUEST_TIMEOUT,
        )
        self._raise_for_status(response)

        payload = response.json()
        data = payload.get("data")
        if not isinstance(data, list) or not data:
            raise InvokeBadRequestError("Sarvam returned no embeddings")

        # The API returns `index` per item; order by it rather than trusting the list order.
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        embeddings = [item.get("embedding") for item in ordered]
        if any(not isinstance(vector, list) for vector in embeddings):
            raise InvokeBadRequestError("Sarvam returned an embedding in an unexpected shape")

        usage = payload.get("usage") or {}
        tokens = usage.get("total_tokens")
        if not isinstance(tokens, int):
            tokens = sum(self._get_num_tokens_by_gpt2(text) for text in texts)

        return TextEmbeddingResult(
            model=model,
            embeddings=embeddings,
            usage=EmbeddingUsage(
                tokens=tokens,
                total_tokens=tokens,
                unit_price=Decimal(0),
                price_unit=Decimal(0),
                total_price=Decimal(0),
                currency="INR",
                latency=time.perf_counter() - started,
            ),
        )

    def get_num_tokens(self, model: str, credentials: dict, texts: list[str]) -> list[int]:
        del model, credentials
        return [self._get_num_tokens_by_gpt2(text) for text in texts]

    def validate_credentials(self, model: str, credentials: dict) -> None:
        try:
            self._invoke(model, credentials, ["Hello from Dify."])
        except Exception as ex:
            raise CredentialsValidateFailedError(str(ex)) from ex

    @property
    def _invoke_error_mapping(self) -> dict[type[Exception], list[type[Exception]]]:
        return super()._invoke_error_mapping
