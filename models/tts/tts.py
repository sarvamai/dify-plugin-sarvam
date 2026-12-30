import base64
import re
from collections.abc import Generator

import requests
from dify_plugin import TTSModel
from dify_plugin.errors.model import CredentialsValidateFailedError, InvokeBadRequestError

from ..common_sarvam import REQUEST_TIMEOUT, _SarvamSpeechMixin

# Unicode script ranges for the languages Bulbul speaks.
_SCRIPTS = [
    ("bn-IN", re.compile(r"[ঀ-৿]")),
    ("pa-IN", re.compile(r"[਀-੿]")),
    ("gu-IN", re.compile(r"[઀-૿]")),
    ("od-IN", re.compile(r"[଀-୿]")),
    ("ta-IN", re.compile(r"[஀-௿]")),
    ("te-IN", re.compile(r"[ఀ-౿]")),
    ("kn-IN", re.compile(r"[ಀ-೿]")),
    ("ml-IN", re.compile(r"[ഀ-ൿ]")),
    ("hi-IN", re.compile(r"[ऀ-ॿ]")),  # Devanagari: Hindi, or Marathi for mr voices
]
# bulbul:v4-flash persona IDs look like <name>_<language>_<style>.
_VOICE_LANGUAGE = {
    "hi": "hi-IN", "enhi": "hi-IN", "en": "en-IN", "bn": "bn-IN", "gu": "gu-IN", "kn": "kn-IN",
    "ml": "ml-IN", "mr": "mr-IN", "od": "od-IN", "pa": "pa-IN", "ta": "ta-IN", "te": "te-IN",
}
# Sentence ends in Latin and Indic scripts (danda, double danda), so long text splits cleanly.
_SENTENCE_END = r"[.!?।॥]"
# Dify sends the stored chat answer to TTS as-is. Reasoning models' answers start with a
# <think> block, which must not be read aloud. An unclosed <think> is truncated reasoning, so
# everything after it goes. Some Dify views wrap reasoning in <details>: only closed blocks are
# dropped, and a stray <details>/<summary> tag is removed on its own, so ordinary text survives.
_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
# Dify's auto-play sends the streamed answer to TTS a few sentences at a time, so a chunk can
# start in the middle of a <think> block: everything before an unmatched </think> is reasoning.
_REASONING_TAIL = re.compile(r"^.*</think>", re.DOTALL | re.IGNORECASE)
_DETAILS_BLOCK = re.compile(r"<details\b[^>]*>.*?</details>", re.DOTALL | re.IGNORECASE)
_STRAY_TAG = re.compile(r"</?(?:details|summary)\b[^>]*>", re.IGNORECASE)
# Markdown is removed only where it is structure, never inside ordinary text such as
# "C#", "5 > 3" or "~Rs 500".
_CODE_FENCE_LINE = re.compile(r"^[ \t]*(?:```|~~~).*(?:\n|$)", re.MULTILINE)
_HORIZONTAL_RULE = re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", re.MULTILINE)
_HEADING_CLOSE = re.compile(r"^([ \t]*#{1,6}[ \t]+.*?)[ \t]+#+[ \t]*$", re.MULTILINE)
_LINE_PREFIX = re.compile(r"^[ \t]*(?:>[ \t]?)*(?:#{1,6}[ \t]+|[-*+][ \t]+)?", re.MULTILINE)
_TABLE_SEPARATOR = re.compile(r"^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)*\|?[ \t]*$", re.MULTILINE)
_TABLE_ROW = re.compile(r"^[ \t]*\|(.*)\|[ \t]*$", re.MULTILINE)
_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_ITALIC = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")
_STRIKE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")
_INLINE_CODE = re.compile(r"`+([^`\n]*)`+")
# Left over when a bold or strikethrough span crosses one of Dify's sentence chunks.
_STRAY_EMPHASIS = re.compile(r"\*\*|~~|(?<!\w)__|__(?!\w)|`")


def _strip_markdown_links(text: str) -> str:
    """Replace links and images with their labels, without rescanning incomplete markup."""
    parts: list[str] = []
    copied = search = 0
    while (opening := text.find("[", search)) != -1:
        closing = text.find("]", opening + 1)
        if closing == -1:
            break
        # Every opening bracket before this closing bracket has the same
        # first possible label end. If it isn't a link, skip them all.
        if not text.startswith("](", closing):
            search = closing + 1
            continue
        end = text.find(")", closing + 2)
        if end == -1:
            break
        start = opening - 1 if opening > copied and text[opening - 1] == "!" else opening
        parts.extend((text[copied:start], text[opening + 1:closing]))
        copied = search = end + 1
    if not parts:
        return text
    parts.append(text[copied:])
    return "".join(parts)


class SarvamText2SpeechModel(_SarvamSpeechMixin, TTSModel):
    def _invoke(
        self,
        model: str,
        tenant_id: str,
        credentials: dict,
        content_text: str,
        voice: str,
        user: str | None = None,
    ) -> Generator[bytes, None, None]:
        content_text = self._speakable_text(content_text or "")
        if not content_text:
            raise InvokeBadRequestError("Text-to-speech input must not be empty")
        voice = self._resolve_voice(model, credentials, voice)
        return self._synthesize_chunks(model, credentials, content_text, voice)

    def validate_credentials(self, model: str, credentials: dict, user: str | None = None) -> None:
        try:
            voice = self._resolve_voice(model, credentials, None)
            self._synthesize(model, credentials, "Hello from Dify.", voice)
        except Exception as ex:
            raise CredentialsValidateFailedError(str(ex)) from ex

    @staticmethod
    def _speakable_text(text: str) -> str:
        """Drop reasoning blocks and markdown structure so only the answer is spoken."""
        text = _THINK_BLOCK.sub(" ", text)
        text = _REASONING_TAIL.sub(" ", text)
        text = _DETAILS_BLOCK.sub(" ", text)
        text = _STRAY_TAG.sub(" ", text)
        text = _CODE_FENCE_LINE.sub("", text)
        text = _HORIZONTAL_RULE.sub("", text)
        text = _TABLE_SEPARATOR.sub("", text)
        text = _HEADING_CLOSE.sub(r"\1", text)
        text = _TABLE_ROW.sub(lambda m: ", ".join(c.strip() for c in m.group(1).split("|") if c.strip()), text)
        text = _LINE_PREFIX.sub("", text)
        text = _strip_markdown_links(text)
        text = _BOLD.sub(r"\2", text)
        text = _STRIKE.sub(r"\1", text)
        text = _ITALIC.sub(r"\1", text)
        text = _INLINE_CODE.sub(r"\1", text)
        text = _STRAY_EMPHASIS.sub("", text)
        return re.sub(r"[ \t]+", " ", text).strip()

    def _resolve_voice(self, model: str, credentials: dict, voice: str | None) -> str:
        """Fall back to the model's default voice when Dify sends a voice from another model."""
        voices = self.get_tts_model_voices(model=model, credentials=credentials) or []
        valid = {item["value"] for item in voices}
        if voice in valid:
            return voice
        default = self._get_model_default_voice(model, credentials)
        if default:
            return str(default)
        if voices:
            return voices[0]["value"]
        raise InvokeBadRequestError(f"No voices configured for {model}")

    def _synthesize_chunks(
        self, model: str, credentials: dict, content_text: str, voice: str
    ) -> Generator[bytes, None, None]:
        limit = self._get_model_word_limit(model, credentials) or 2500
        for sentence in self._split_text_into_sentences(
            content_text, max_length=limit, pattern=_SENTENCE_END
        ):
            if chunk := sentence.strip():
                yield self._synthesize(model, credentials, chunk, voice)

    def _synthesize(self, model: str, credentials: dict, text: str, voice: str) -> bytes:
        payload = {
            "text": text,
            "model": model,
            "speaker": voice,
            "language_code": self._language_code(text, voice),
            "output_audio_codec": self._get_model_audio_type(model, credentials) or "mp3",
        }
        response = requests.post(
            f"{self._api_root(credentials)}/text-to-speech",
            headers=self._headers(credentials),
            json=payload,
            timeout=REQUEST_TIMEOUT,
            # The key is in a custom header, which requests keeps on a cross-host redirect.
            allow_redirects=False,
        )
        self._raise_for_status(response)
        audios = response.json().get("audios") or []
        if not audios:
            raise InvokeBadRequestError("Sarvam returned no audio")
        return b"".join(base64.b64decode(audio) for audio in audios)

    @staticmethod
    def _language_code(text: str, voice: str) -> str:
        """Pick Bulbul's required language_code.

        Dify's TTS call carries no language, so use the script of the text, which is what
        Bulbul has to pronounce. Latin-only text falls back to the persona's language
        (e.g. simran_en_customer -> en-IN), then to en-IN.
        """
        voice_parts = voice.split("_")
        voice_language = _VOICE_LANGUAGE.get(voice_parts[1]) if len(voice_parts) > 2 else None
        for language, pattern in _SCRIPTS:
            if pattern.search(text):
                if language == "hi-IN" and voice_language == "mr-IN":
                    return "mr-IN"
                return language
        if voice_language and voice_language != "hi-IN":
            return voice_language
        return "en-IN"
