from typing import IO

import requests
from dify_plugin import Speech2TextModel
from dify_plugin.errors.model import CredentialsValidateFailedError, InvokeBadRequestError

from ..common_sarvam import REQUEST_TIMEOUT, _SarvamSpeechMixin
from .batch import transcribe_batch

# Sarvam rejects uploads without an audio content type. Dify hands the plugin a
# temporary file with no usable name, so the type is detected from the file header.
_DEFAULT_TYPE = ("audio.mp3", "audio/mpeg")

# Sarvam's REST endpoint takes clips up to 30 seconds. When it rejects a longer
# file, the same audio is retried through the batch job API instead.
_REST_LIMIT_HINTS = (
    "duration",
    "too long",
    "longer than",
    "exceed",
    "maximum",
    "30 second",
    "size",
)


def _is_length_rejection(message: str) -> bool:
    lowered = message.lower()
    return any(hint in lowered for hint in _REST_LIMIT_HINTS)


def _detect_audio_type(header: bytes) -> tuple[str, str]:
    if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "audio.wav", "audio/wav"
    if header.startswith(b"fLaC"):
        return "audio.flac", "audio/flac"
    if header.startswith(b"OggS"):
        return ("audio.opus", "audio/opus") if b"OpusHead" in header[:64] else ("audio.ogg", "audio/ogg")
    if header[4:8] == b"ftyp":
        return "audio.m4a", "audio/mp4"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio.webm", "audio/webm"
    if header[:4] == b"FORM" and header[8:12] in (b"AIFF", b"AIFC"):
        return "audio.aiff", "audio/aiff"
    if header.startswith(b"#!AMR"):
        return "audio.amr", "audio/amr"
    if header.startswith(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11"):
        return "audio.wma", "audio/x-ms-wma"
    if len(header) > 1 and header[0] == 0xFF and header[1] & 0xF6 == 0xF0:
        return "audio.aac", "audio/aac"  # ADTS AAC (layer bits 00)
    return _DEFAULT_TYPE  # MP3 (ID3 tag or MPEG frame sync) and anything else


class SarvamSpeech2TextModel(_SarvamSpeechMixin, Speech2TextModel):
    """Saaras speech-to-text.

    Short clips go through the REST endpoint; recordings longer than its 30-second
    limit are retried through the batch job API, which accepts up to two hours.
    The spoken language is detected automatically, and the transcript is returned
    in the language that was spoken.
    """

    def _invoke(self, model: str, credentials: dict, file: IO[bytes], user: str | None = None) -> str:
        return self._transcribe(model, credentials, file)

    def validate_credentials(self, model: str, credentials: dict) -> None:
        try:
            with open(self._get_demo_file_path(), "rb") as audio_file:
                self._transcribe(model, credentials, audio_file)
        except Exception as ex:
            raise CredentialsValidateFailedError(str(ex)) from ex

    def _transcribe(self, model: str, credentials: dict, file: IO[bytes]) -> str:
        audio = file.read()
        if not audio:
            raise InvokeBadRequestError("Speech-to-text input must not be empty")
        filename, content_type = _detect_audio_type(audio[:64])
        try:
            return self._transcribe_rest(model, credentials, audio, filename, content_type)
        except InvokeBadRequestError as exc:
            if not _is_length_rejection(str(exc)):
                raise
        return self._transcribe_batch(model, credentials, audio, filename, content_type)

    def _transcribe_rest(
        self, model: str, credentials: dict, audio: bytes, filename: str, content_type: str
    ) -> str:
        response = requests.post(
            f"{self._api_root(credentials)}/speech-to-text",
            headers=self._headers(credentials),
            data={"model": model, "mode": "transcribe"},
            files={"file": (filename, audio, content_type)},
            timeout=REQUEST_TIMEOUT,
            # The key is in a custom header, which requests keeps on a cross-host redirect.
            allow_redirects=False,
        )
        self._raise_for_status(response)
        transcript = response.json().get("transcript")
        if not isinstance(transcript, str):
            raise InvokeBadRequestError("Sarvam returned no transcript")
        return transcript

    def _transcribe_batch(
        self, model: str, credentials: dict, audio: bytes, filename: str, content_type: str
    ) -> str:
        return transcribe_batch(
            headers=self._headers(credentials),
            audio=audio,
            filename=filename,
            content_type=content_type,
            model=model,
            raise_for_status=self._raise_for_status,
        )
