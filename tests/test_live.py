import json
import os

import pytest

from dify_plugin.entities.model.message import (
    ImagePromptMessageContent,
    PromptMessageTool,
    TextPromptMessageContent,
    UserPromptMessage,
)
from models.llm.llm import SarvamLargeLanguageModel

pytestmark = pytest.mark.live

API_KEY = os.getenv("SARVAM_API_KEY")
MODELS = [
    "sarvam-105b",
    "sarvam-105b-conversations",
    "glm5.3",
    "glm5.3-flash",
    "gemma4",
    "deepseekv4.1-flash-1214",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1017-interactive",
    "qwen38-27b",
]
REASONING_MODELS = {
    "sarvam-105b",
    "glm5.3",
    "glm5.3-flash",
    "gemma4",
    "deepseekv4.1-flash-1214",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1017-interactive",
}

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not API_KEY, reason="SARVAM_API_KEY is not set"),
]


def invoke(model: str, parameters: dict, **overrides):
    llm = SarvamLargeLanguageModel(model_schemas=[])
    params = {
        "model": model,
        "credentials": {"api_key": API_KEY},
        "prompt_messages": [UserPromptMessage(content="Reply with exactly OK")],
        "model_parameters": parameters,
        "stream": False,
    }
    params.update(overrides)
    return llm._invoke(**params)


@pytest.mark.parametrize("model", MODELS)
def test_live_non_stream(model: str) -> None:
    parameters = {"max_tokens": 1024}
    if model in REASONING_MODELS:
        parameters["reasoning_effort"] = "low"
    result = invoke(model, parameters)
    assert result.usage.prompt_tokens > 0
    assert result.message.content is not None


def test_live_stream() -> None:
    chunks = list(
        invoke(
            "sarvam-105b",
            {"max_tokens": 512, "reasoning_effort": "low"},
            stream=True,
        )
    )
    assert chunks
    text = "".join(chunk.delta.message.content or "" for chunk in chunks)
    assert text


def test_live_tool_call() -> None:
    tool = PromptMessageTool(
        name="ping",
        description="Return a ping marker.",
        parameters={"type": "object", "properties": {}},
    )
    result = invoke(
        "glm5.3-flash",
        {"max_tokens": 512, "reasoning_effort": "low"},
        prompt_messages=[UserPromptMessage(content="Call ping exactly once.")],
        tools=[tool],
    )
    assert result.message.tool_calls
    assert result.message.tool_calls[0].function.name == "ping"


def test_live_vision() -> None:
    image = ImagePromptMessageContent(
        format="png",
        mime_type="image/png",
        base64_data=(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        ),
    )
    result = invoke(
        "gemma4",
        {"max_tokens": 128, "reasoning_effort": "none"},
        prompt_messages=[
            UserPromptMessage(
                content=[
                    TextPromptMessageContent(data="What color is this image?"),
                    image,
                ]
            )
        ],
    )
    assert result.message.content


def test_live_json_object() -> None:
    result = invoke(
        "sarvam-105b",
        {
            "max_tokens": 256,
            "reasoning_effort": "none",
            "response_format": "json_object",
        },
        prompt_messages=[UserPromptMessage(content='Return {"ok": true} as JSON')],
    )
    assert json.loads(result.message.content) == {"ok": True}


def test_live_qwen_reasons_by_default_and_none_turns_it_off() -> None:
    reasoned = invoke("qwen38-27b", {"max_tokens": 2048})
    assert reasoned.message.content.startswith("<think>\n")
    direct = invoke("qwen38-27b", {"max_tokens": 256, "reasoning_effort": "none"})
    assert direct.message.content
    assert not direct.message.content.startswith("<think>")


def test_live_qwen_json_with_reasoning_off() -> None:
    result = invoke(
        "qwen38-27b",
        {"max_tokens": 256, "reasoning_effort": "none", "response_format": "json_object"},
        prompt_messages=[UserPromptMessage(content='Return {"ok": true} as JSON')],
    )
    assert json.loads(result.message.content) == {"ok": True}


def test_live_qwen_json_with_default_reasoning() -> None:
    """Dify's structured-output nodes send a JSON format without a reasoning setting."""
    result = invoke(
        "qwen38-27b",
        {"max_tokens": 256, "response_format": "json_object"},
        prompt_messages=[UserPromptMessage(content='Return {"ok": true} as JSON')],
    )
    assert json.loads(result.message.content) == {"ok": True}


def test_live_qwen_vision() -> None:
    image = ImagePromptMessageContent(
        format="png",
        mime_type="image/png",
        base64_data=(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        ),
    )
    result = invoke(
        "qwen38-27b",
        {"max_tokens": 128, "reasoning_effort": "none"},
        prompt_messages=[
            UserPromptMessage(content=[TextPromptMessageContent(data="What color is this image?"), image])
        ],
    )
    assert result.message.content


def test_live_bad_key_is_an_authorization_error() -> None:
    from dify_plugin.errors.model import InvokeAuthorizationError

    with pytest.raises(InvokeAuthorizationError):
        invoke("sarvam-105b", {"max_tokens": 16}, credentials={"api_key": "not-a-real-key"})


# --- speech (Bulbul text-to-speech, Saaras speech-to-text) ---------------


def _speech_models():
    import glob
    import tempfile

    import yaml

    from dify_plugin.entities.model import AIModelEntity
    from models.speech2text.speech2text import SarvamSpeech2TextModel
    from models.tts.tts import SarvamText2SpeechModel

    def schemas(kind: str) -> list:
        return [
            AIModelEntity(**yaml.safe_load(open(f)))
            for f in glob.glob(f"models/{kind}/*.yaml")
            if not f.endswith("_position.yaml")
        ]

    return SarvamText2SpeechModel(model_schemas=schemas("tts")), SarvamSpeech2TextModel(
        model_schemas=schemas("speech2text")
    ), tempfile


@pytest.mark.parametrize(
    ("model", "voice", "text"),
    [
        ("bulbul:v4-flash", "shubh_enhi_ads", "नमस्ते, आप कैसे हैं?"),
        ("bulbul:v4-flash", "simran_en_customer", "Hello, how can I help you today?"),
        ("bulbul:v4-flash", "gokul_ta_narration", "வணக்கம், எப்படி இருக்கிறீர்கள்?"),
    ],
)
def test_live_tts_round_trip_through_stt(model: str, voice: str, text: str) -> None:
    tts, stt, tempfile = _speech_models()
    credentials = {"api_key": API_KEY}
    audio = b"".join(tts.invoke(model=model, tenant_id="t", credentials=dict(credentials), content_text=text, voice=voice))
    assert audio[:2] in (b"\xff\xf3", b"\xff\xfb", b"ID")  # MP3
    # Dify passes the audio to the plugin as an unnamed temporary file.
    with tempfile.NamedTemporaryFile(mode="w+b") as tmp:
        tmp.write(audio)
        tmp.flush()
        tmp.seek(0)
        transcript = stt.invoke(model="saaras:v4", credentials=dict(credentials), file=tmp.file)
    strip = str.maketrans("", "", ",.?!।")
    assert transcript.translate(strip).lower().split() == text.translate(strip).lower().split()


def test_live_speech_credentials() -> None:
    tts, stt, _ = _speech_models()
    tts.validate_credentials("bulbul:v4-flash", {"api_key": API_KEY})
    stt.validate_credentials("saaras:v4", {"api_key": API_KEY})
