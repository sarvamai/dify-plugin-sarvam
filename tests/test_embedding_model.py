"""Tests for the Sarvam text-embedding model. No network, no API key."""

import glob
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from dify_plugin.entities.model import AIModelEntity
from dify_plugin.errors.model import CredentialsValidateFailedError, InvokeBadRequestError

from models.text_embedding.text_embedding import SarvamTextEmbeddingModel

ROOT = Path(__file__).resolve().parents[1]


def _schemas() -> list[AIModelEntity]:
    return [
        AIModelEntity(**yaml.safe_load(Path(f).read_text()))
        for f in sorted(glob.glob(str(ROOT / "models" / "text_embedding" / "*.yaml")))
    ]


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload


@pytest.fixture
def model() -> SarvamTextEmbeddingModel:
    return SarvamTextEmbeddingModel(model_schemas=_schemas())


def test_request_shape(model: SarvamTextEmbeddingModel) -> None:
    payload = {"data": [{"index": 0, "embedding": [0.1, 0.2]}], "usage": {"total_tokens": 3}}
    with patch(
        "models.text_embedding.text_embedding.requests.post", return_value=FakeResponse(payload)
    ) as post:
        result = model._invoke("embeddinggemma-2", {"api_key": "k"}, ["hello"])

    url = post.call_args.args[0]
    kwargs = post.call_args.kwargs
    assert url == "https://api.sarvam.ai/v2/embeddings"
    assert kwargs["headers"]["api-subscription-key"] == "k"
    assert kwargs["json"] == {
        "model": "embeddinggemma-2",
        "input": ["hello"],
        "encoding_format": "float",
    }
    assert result.embeddings == [[0.1, 0.2]]
    assert result.usage.total_tokens == 3


def test_embeddings_are_ordered_by_index(model: SarvamTextEmbeddingModel) -> None:
    payload = {
        "data": [
            {"index": 1, "embedding": [0.3, 0.4]},
            {"index": 0, "embedding": [0.1, 0.2]},
        ],
        "usage": {"total_tokens": 6},
    }
    with patch(
        "models.text_embedding.text_embedding.requests.post", return_value=FakeResponse(payload)
    ):
        result = model._invoke("embeddinggemma-2", {"api_key": "k"}, ["a", "b"])

    assert result.embeddings == [[0.1, 0.2], [0.3, 0.4]]


def test_empty_input_is_rejected(model: SarvamTextEmbeddingModel) -> None:
    with pytest.raises(InvokeBadRequestError):
        model._invoke("embeddinggemma-2", {"api_key": "k"}, [])


def test_missing_vectors_raise(model: SarvamTextEmbeddingModel) -> None:
    with patch(
        "models.text_embedding.text_embedding.requests.post",
        return_value=FakeResponse({"data": []}),
    ):
        with pytest.raises(InvokeBadRequestError):
            model._invoke("embeddinggemma-2", {"api_key": "k"}, ["hello"])


def test_not_enabled_account_surfaces_as_a_validation_failure(
    model: SarvamTextEmbeddingModel,
) -> None:
    # EmbeddingGemma 2 is Provisioned Throughput: an account without it gets a 404.
    with patch(
        "models.text_embedding.text_embedding.requests.post",
        return_value=FakeResponse({"error": {"message": "model not found"}}, status_code=404),
    ):
        with pytest.raises(CredentialsValidateFailedError):
            model.validate_credentials("embeddinggemma-2", {"api_key": "k"})
