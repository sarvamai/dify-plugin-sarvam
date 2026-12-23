import base64
import glob
import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import requests
import yaml

from dify_plugin.entities.model import AIModelEntity
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)
from models.llm.llm import USER_AGENT
from models.speech2text.batch import extract_transcript
from models.speech2text.speech2text import SarvamSpeech2TextModel, _detect_audio_type
from models.tts.tts import SarvamText2SpeechModel

ROOT = Path(__file__).resolve().parents[1]


def _schemas(kind: str) -> list[AIModelEntity]:
    return [
        AIModelEntity(**yaml.safe_load(Path(f).read_text()))
        for f in sorted(glob.glob(str(ROOT / "models" / kind / "*.yaml")))
        if not f.endswith("_position.yaml")
    ]


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload


def _tts_ok(*_args, **_kwargs) -> FakeResponse:
    return FakeResponse({"request_id": "r", "audios": [base64.b64encode(b"ID3audio").decode()]})


@pytest.fixture
def tts() -> SarvamText2SpeechModel:
    return SarvamText2SpeechModel(model_schemas=_schemas("tts"))


@pytest.fixture
def stt() -> SarvamSpeech2TextModel:
    return SarvamSpeech2TextModel(model_schemas=_schemas("speech2text"))


# --- text-to-speech -------------------------------------------------------


def test_tts_request_shape(tts: SarvamText2SpeechModel) -> None:
    with patch("models.tts.tts.requests.post", side_effect=_tts_ok) as post:
        audio = b"".join(
            tts._invoke("bulbul:v4-flash", "t", {"api_key": "k"}, "नमस्ते", "simran_hi_assistant")
        )
    assert audio == b"ID3audio"
    url = post.call_args.args[0]
    kwargs = post.call_args.kwargs
    assert url == "https://api.sarvam.ai/text-to-speech"
    assert kwargs["headers"] == {"api-subscription-key": "k", "User-Agent": USER_AGENT}
    assert kwargs["json"] == {
        "text": "नमस्ते",
        "model": "bulbul:v4-flash",
        "speaker": "simran_hi_assistant",
        "language_code": "hi-IN",
        "output_audio_codec": "mp3",
    }


@pytest.mark.parametrize(
    "stored_endpoint",
    [None, "https://api.sarvam.ai/v2", "https://proxy.example.com", "http://169.254.169.254"],
)
def test_tts_always_calls_sarvam(tts: SarvamText2SpeechModel, stored_endpoint) -> None:
    credentials = {"api_key": "k"}
    if stored_endpoint:
        credentials["endpoint_url"] = stored_endpoint
    with patch("models.tts.tts.requests.post", side_effect=_tts_ok) as post:
        list(tts._invoke("bulbul:v4-flash", "t", credentials, "Hello", "shubh_enhi_ads"))
    assert post.call_args.args[0] == "https://api.sarvam.ai/text-to-speech"


@pytest.mark.parametrize(
    ("text", "voice", "language"),
    [
        ("নমস্কার", "shubh", "bn-IN"),
        ("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "shubh", "pa-IN"),
        ("નમસ્તે", "shubh", "gu-IN"),
        ("ନମସ୍କାର", "shubh", "od-IN"),
        ("வணக்கம்", "shubh", "ta-IN"),
        ("నమస్కారం", "shubh", "te-IN"),
        ("ನಮಸ್ಕಾರ", "shubh", "kn-IN"),
        ("നമസ്കാരം", "shubh", "ml-IN"),
        ("नमस्ते", "shubh", "hi-IN"),
        ("नमस्कार", "neha_mr_narration", "mr-IN"),
        ("Hello", "shubh", "en-IN"),
        ("Hello", "gokul_ta_narration", "ta-IN"),
        ("Hello", "shubh_enhi_ads", "en-IN"),
        ("Hello", "amit_hi_conversational", "en-IN"),
        ("Order 42 नमस्ते", "simran_en_customer", "hi-IN"),
    ],
)
def test_language_code_from_script_then_voice(text: str, voice: str, language: str) -> None:
    assert SarvamText2SpeechModel._language_code(text, voice) == language


def test_voice_from_other_model_falls_back_to_default(tts: SarvamText2SpeechModel) -> None:
    with patch("models.tts.tts.requests.post", side_effect=_tts_ok) as post:
        list(tts._invoke("bulbul:v4-flash", "t", {"api_key": "k"}, "Hello", "shubh"))
    assert post.call_args.kwargs["json"]["speaker"] == "shubh_enhi_ads"
    with patch("models.tts.tts.requests.post", side_effect=_tts_ok) as post:
        list(tts._invoke("bulbul:v4-flash", "t", {"api_key": "k"}, "Hello", "alloy"))
    assert post.call_args.kwargs["json"]["speaker"] == "shubh_enhi_ads"


def test_long_text_is_split_under_the_limit(tts: SarvamText2SpeechModel) -> None:
    sentence = "यह एक लंबा परीक्षण वाक्य है जिसे कई हिस्सों में बांटा जाना चाहिए। "
    text = sentence * 60
    with patch("models.tts.tts.requests.post", side_effect=_tts_ok) as post:
        chunks = list(tts._invoke("bulbul:v4-flash", "t", {"api_key": "k"}, text, "shubh_enhi_ads"))
    sent = [c.kwargs["json"]["text"] for c in post.call_args_list]
    assert len(chunks) == len(sent) >= 2
    assert all(len(s) <= 2500 for s in sent)
    assert all(s.endswith("।") for s in sent)
    assert "".join(sent).replace(" ", "") == text.replace(" ", "")


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("<think>\nThe user wants Hindi.\n</think>भारत की राजधानी नई दिल्ली है।", "भारत की राजधानी नई दिल्ली है।"),
        ("<think>unfinished reasoning", ""),
        ("<details style='x'><summary>Thinking</summary>plan</details>Hello there.", "Hello there."),
        ("**Bold** and `code` with a [link](https://x.y)\n# Heading", "Bold and code with a link\nHeading"),
        ("plain text", "plain text"),
        ("Rated C# > Java; 5 > 3 | ~Rs 500 #1 pick", "Rated C# > Java; 5 > 3 | ~Rs 500 #1 pick"),
        ("Use <details> tags in HTML. They hide content.", "Use tags in HTML. They hide content."),
        ("> quoted\n- item one\n* item two\n1. first", "quoted\nitem one\nitem two\n1. first"),
        ("| City | State |\n|---|---|\n| Pune | MH |", "City, State\n\nPune, MH"),
        ("~~old~~ new, *really* and 2 * 3 * 4", "old new, really and 2 * 3 * 4"),
        ("```python\nx = 1\n```\nDone", "x = 1\nDone"),
        ("I should answer briefly. Use one sentence.\n</think>**New Delhi is the capital.", "New Delhi is the capital."),
        ("It is in north India.** Thanks!", "It is in north India. Thanks!"),
        ("**Bold start only", "Bold start only"),
        ("end of ~~old~~ text~~ and more", "end of old text and more"),
        ("## Title ##", "Title"),
        ("a lone ` backtick", "a lone backtick"),
        ("keep snake__case and C# and 5 > 3", "keep snake__case and C# and 5 > 3"),
    ],
)
def test_reasoning_and_markdown_are_not_spoken(text: str, spoken: str) -> None:
    assert SarvamText2SpeechModel._speakable_text(text) == spoken


def test_answer_with_reasoning_sends_only_the_answer(tts: SarvamText2SpeechModel) -> None:
    answer = "<think>\nThe user wants a short answer.\n</think>भारत की राजधानी नई दिल्ली है।"
    with patch("models.tts.tts.requests.post", side_effect=_tts_ok) as post:
        list(tts._invoke("bulbul:v4-flash", "t", {"api_key": "k"}, answer, "shubh_enhi_ads"))
    assert post.call_args.kwargs["json"]["text"] == "भारत की राजधानी नई दिल्ली है।"
    assert post.call_args.kwargs["json"]["language_code"] == "hi-IN"


def test_reasoning_only_answer_is_rejected(tts: SarvamText2SpeechModel) -> None:
    with pytest.raises(InvokeBadRequestError):
        tts._invoke("bulbul:v4-flash", "t", {"api_key": "k"}, "<think>only thoughts</think>", "shubh_enhi_ads")


def test_empty_text_is_rejected(tts: SarvamText2SpeechModel) -> None:
    with pytest.raises(InvokeBadRequestError):
        tts._invoke("bulbul:v4-flash", "t", {"api_key": "k"}, "   ", "shubh_enhi_ads")


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (400, InvokeBadRequestError),
        (402, InvokeBadRequestError),
        (403, InvokeAuthorizationError),
        (429, InvokeRateLimitError),
        (503, InvokeServerUnavailableError),
    ],
)
def test_http_errors_map_to_dify_errors(tts: SarvamText2SpeechModel, status: int, error) -> None:
    body = {"error": {"message": "boom", "code": "x"}}
    with patch("models.tts.tts.requests.post", return_value=FakeResponse(body, status)):
        with pytest.raises(error, match="boom"):
            list(tts._invoke("bulbul:v4-flash", "t", {"api_key": "k"}, "Hello", "shubh_enhi_ads"))


def test_tts_validate_credentials_wraps_errors(tts: SarvamText2SpeechModel) -> None:
    body = {"error": {"message": "Invalid or missing authentication credentials"}}
    with patch("models.tts.tts.requests.post", return_value=FakeResponse(body, 403)):
        with pytest.raises(CredentialsValidateFailedError):
            tts.validate_credentials("bulbul:v4-flash", {"api_key": "bad"})


# --- speech-to-text -------------------------------------------------------


def test_stt_request_shape(stt: SarvamSpeech2TextModel) -> None:
    wav = b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x00" * 32
    ok = FakeResponse({"request_id": "r", "transcript": "नमस्ते"})
    with patch("models.speech2text.speech2text.requests.post", return_value=ok) as post:
        assert stt._invoke("saaras:v4", {"api_key": "k"}, io.BytesIO(wav)) == "नमस्ते"
    url = post.call_args.args[0]
    kwargs = post.call_args.kwargs
    assert url == "https://api.sarvam.ai/speech-to-text"
    assert kwargs["headers"] == {"api-subscription-key": "k", "User-Agent": USER_AGENT}
    assert kwargs["data"] == {"model": "saaras:v4", "mode": "transcribe"}
    assert kwargs["files"]["file"] == ("audio.wav", wav, "audio/wav")
    assert kwargs["allow_redirects"] is False


@pytest.mark.parametrize(
    ("header", "content_type"),
    [
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav"),
        (b"ID3\x04\x00\x00\x00\x00\x00\x00", "audio/mpeg"),
        (b"\xff\xf3\xc0\x00", "audio/mpeg"),
        (b"\xff\xfb\x90\x00", "audio/mpeg"),
        (b"\xff\xf1\x50\x80", "audio/aac"),
        (b"fLaC\x00\x00\x00\x22", "audio/flac"),
        (b"OggS\x00\x02" + b"\x00" * 22 + b"OpusHead", "audio/opus"),
        (b"OggS\x00\x02" + b"\x00" * 22 + b"\x01vorbis", "audio/ogg"),
        (b"\x00\x00\x00\x20ftypM4A ", "audio/mp4"),
        (b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81", "audio/webm"),
        (b"FORM\x00\x00\x00\x00AIFF", "audio/aiff"),
        (b"#!AMR\n", "audio/amr"),
        (b"\x30\x26\xb2\x75\x8e\x66\xcf\x11", "audio/x-ms-wma"),
        (b"unknown", "audio/mpeg"),
    ],
)
def test_detect_audio_type(header: bytes, content_type: str) -> None:
    assert _detect_audio_type(header)[1] == content_type


def test_stt_empty_file_is_rejected(stt: SarvamSpeech2TextModel) -> None:
    with pytest.raises(InvokeBadRequestError):
        stt._invoke("saaras:v4", {"api_key": "k"}, io.BytesIO(b""))


def test_stt_error_surfaces_sarvam_message(stt: SarvamSpeech2TextModel) -> None:
    body = {"error": {"message": "Audio duration exceeds the 30 second limit"}}
    with patch("models.speech2text.speech2text.requests.post", return_value=FakeResponse(body, 400)):
        with pytest.raises(InvokeBadRequestError, match="30 second"):
            stt._invoke("saaras:v4", {"api_key": "k"}, io.BytesIO(b"ID3data"))


# --- model metadata -------------------------------------------------------


def test_tts_models_and_voices() -> None:
    models = {m.model: m for m in _schemas("tts")}
    assert set(models) == {"bulbul:v4-flash"}
    expected = {"bulbul:v4-flash": ("shubh_enhi_ads", 222, "0.002")}
    for name, (default, count, inr_per_char) in expected.items():
        props = {k.value if hasattr(k, "value") else k: v for k, v in models[name].model_properties.items()}
        voices = [v["mode"] for v in props["voices"]]
        assert props["default_voice"] == default
        assert default in voices
        assert len(voices) == len(set(voices)) == count
        assert props["word_limit"] == 2500
        assert props["audio_type"] == "mp3"
        pricing = models[name].pricing
        assert float(pricing.unit) == pytest.approx(0.001)
        assert float(pricing.input) == pytest.approx(float(inr_per_char) * 1000 / 94)
    assert all(v["mode"].count("_") >= 2 for v in _voices(models["bulbul:v4-flash"]))


def _voices(model: AIModelEntity) -> list[dict]:
    props = {k.value if hasattr(k, "value") else k: v for k, v in model.model_properties.items()}
    return props["voices"]


def test_stt_model() -> None:
    (model,) = _schemas("speech2text")
    assert model.model == "saaras:v4"


def test_provider_and_manifest_enable_speech() -> None:
    provider = yaml.safe_load((ROOT / "provider" / "sarvam.yaml").read_text())
    manifest = yaml.safe_load((ROOT / "manifest.yaml").read_text())
    assert provider["supported_model_types"] == ["llm", "tts", "speech2text"]
    assert "models/tts/tts.py" in provider["extra"]["python"]["model_sources"]
    assert "models/speech2text/speech2text.py" in provider["extra"]["python"]["model_sources"]
    permission = manifest["resource"]["permission"]["model"]
    assert permission["tts"] is True and permission["speech2text"] is True
    assert provider["models"]["tts"] == {"predefined": ["models/tts/*.yaml"]}


def test_speech_requests_do_not_follow_redirects(tts: SarvamText2SpeechModel) -> None:
    with patch("models.tts.tts.requests.post", side_effect=_tts_ok) as post:
        list(tts._invoke("bulbul:v4-flash", "t", {"api_key": "k"}, "Hello", "shubh_enhi_ads"))
    assert post.call_args.kwargs["allow_redirects"] is False


def test_speech_408_is_a_connection_error() -> None:
    from dify_plugin.errors.model import InvokeConnectionError

    from models.common_sarvam import _SarvamSpeechMixin

    class Resp:
        ok = False
        status_code = 408
        text = "timeout"

        def json(self):
            return {"error": {"message": "timeout"}}

    with pytest.raises(InvokeConnectionError):
        _SarvamSpeechMixin._raise_for_status(Resp())


# --- batch transcription --------------------------------------------------


class _BatchResponse:
    def __init__(self, payload=None, ok=True, status_code=200, text=""):
        self._payload = payload if payload is not None else {}
        self.ok = ok
        self.status_code = status_code
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"status {self.status_code}")


def _router(*, init=None, upload=None, start=None, status=None, download=None):
    """One dispatcher for the shared `requests` module.

    Both modules import the same `requests` object, so patching one path patches
    both. Routing on the URL keeps each test honest about what was called.
    """
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/speech-to-text/job/v1"):
            return init
        if url.endswith("/upload-files"):
            return upload
        if url.endswith("/start"):
            return start
        if url.endswith("/download-files"):
            return download
        return _rest_too_long()

    return post, calls


def _rest_too_long(*_args, **_kwargs):
    return _BatchResponse(
        {"error": {"message": "Audio duration exceeds the 30 second limit"}},
        ok=False,
        status_code=400,
        text="Audio duration exceeds the 30 second limit",
    )


_LONG = b"RIFF....WAVE" + b"\x00" * 64


def test_long_audio_falls_back_to_batch(stt: SarvamSpeech2TextModel) -> None:
    status = {"job_state": "Completed", "job_details": [{"outputs": [{"file_name": "0.json"}]}]}
    post, calls = _router(
        init=_BatchResponse({"job_id": "job_1"}),
        upload=_BatchResponse({"upload_urls": {"audio.wav": {"file_url": "https://up/x"}}}),
        start=_BatchResponse({"job_state": "Running"}),
        download=_BatchResponse({"download_urls": {"0.json": {"file_url": "https://down/0.json"}}}),
    )
    with (
        patch("models.speech2text.batch.requests.post", side_effect=post),
        patch("models.speech2text.batch.requests.put", return_value=_BatchResponse(ok=True)),
        patch("models.speech2text.batch.requests.get") as get,
        patch("models.speech2text.batch.time.sleep"),
    ):
        get.side_effect = [_BatchResponse(status), _BatchResponse({"transcript": "namaste"})]
        transcript = stt._invoke("saaras:v4", {"api_key": "k"}, io.BytesIO(_LONG))

    assert transcript == "namaste"
    job_calls = [url for url, _ in calls if "/job/v1" in url]
    assert job_calls[0].endswith("/speech-to-text/job/v1")
    init_call = next(kwargs for url, kwargs in calls if url.endswith("/speech-to-text/job/v1"))
    assert init_call["json"] == {"job_parameters": {"model": "saaras:v4", "mode": "transcribe"}}


def test_short_audio_never_starts_a_job(stt: SarvamSpeech2TextModel) -> None:
    with patch(
        "models.speech2text.batch.requests.post",
        return_value=_BatchResponse({"transcript": "short clip"}),
    ) as post:
        assert stt._invoke("saaras:v4", {"api_key": "k"}, io.BytesIO(b"ID3abc")) == "short clip"
    assert post.call_count == 1
    assert "/job/" not in post.call_args.args[0]


def test_batch_failure_surfaces_the_reason(stt: SarvamSpeech2TextModel) -> None:
    status = {"job_state": "Failed", "error_message": "unsupported codec"}
    post, _ = _router(
        init=_BatchResponse({"job_id": "job_2"}),
        upload=_BatchResponse({"upload_urls": {"audio.wav": {"file_url": "https://up/x"}}}),
        start=_BatchResponse({"job_state": "Running"}),
    )
    with (
        patch("models.speech2text.batch.requests.post", side_effect=post),
        patch("models.speech2text.batch.requests.put", return_value=_BatchResponse(ok=True)),
        patch("models.speech2text.batch.requests.get", return_value=_BatchResponse(status)),
        patch("models.speech2text.batch.time.sleep"),
    ):
        with pytest.raises(InvokeBadRequestError, match="unsupported codec"):
            stt._invoke("saaras:v4", {"api_key": "k"}, io.BytesIO(_LONG))


def test_batch_poll_timeout_raises(stt: SarvamSpeech2TextModel) -> None:
    post, _ = _router(
        init=_BatchResponse({"job_id": "job_3"}),
        upload=_BatchResponse({"upload_urls": {"audio.wav": {"file_url": "https://up/x"}}}),
        start=_BatchResponse({"job_state": "Running"}),
    )
    with (
        patch("models.speech2text.batch.requests.post", side_effect=post),
        patch("models.speech2text.batch.requests.put", return_value=_BatchResponse(ok=True)),
        patch(
            "models.speech2text.batch.requests.get",
            return_value=_BatchResponse({"job_state": "Running"}),
        ),
        patch("models.speech2text.batch.time.sleep"),
        patch("models.speech2text.batch.POLL_TIMEOUT", 0.0),
    ):
        with pytest.raises(InvokeServerUnavailableError):
            stt._invoke("saaras:v4", {"api_key": "k"}, io.BytesIO(_LONG))


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"transcript": "hello"}, "hello"),
        ({"diarized_transcript": [{"transcript": "a"}, {"transcript": "b"}]}, "a b"),
        ([{"transcript": "x"}, {"transcript": "y"}], "x y"),
        ({"nothing": 1}, None),
    ],
)
def test_extract_transcript_shapes(payload, expected) -> None:
    assert extract_transcript(payload) == expected
