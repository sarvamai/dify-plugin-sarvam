import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO

import httpx
import requests
from dify_plugin import Speech2TextModel
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeServerUnavailableError,
)
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError

from ..common_sarvam import REQUEST_TIMEOUT, _SarvamSpeechMixin
from ..llm.llm import USER_AGENT

_BATCH_MODEL = "saaras:v4-batch"
_BATCH_WAIT_SECONDS = 120

# Sarvam rejects uploads without an audio content type. Dify hands the plugin a
# temporary file with no usable name, so the type is detected from the file header.
_DEFAULT_TYPE = ("audio.mp3", "audio/mpeg")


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
    """Saaras speech-to-text through REST or the opt-in batch model.

    The spoken language is detected automatically, and the transcript is returned
    in the language that was spoken.
    """

    def _invoke(self, model: str, credentials: dict, file: IO[bytes], user: str | None = None) -> str:
        if model == _BATCH_MODEL:
            return self._transcribe_batch(credentials, file)
        return self._transcribe(model, credentials, file)

    def validate_credentials(self, model: str, credentials: dict) -> None:
        try:
            with open(self._get_demo_file_path(), "rb") as audio_file:
                self._transcribe("saaras:v4" if model == _BATCH_MODEL else model, credentials, audio_file)
        except Exception as ex:
            raise CredentialsValidateFailedError(str(ex)) from ex

    def _transcribe(self, model: str, credentials: dict, file: IO[bytes]) -> str:
        audio = file.read()
        if not audio:
            raise InvokeBadRequestError("Speech-to-text input must not be empty")
        filename, content_type = _detect_audio_type(audio[:64])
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

    def _transcribe_batch(self, credentials: dict, file: IO[bytes]) -> str:
        audio = file.read()
        if not audio:
            raise InvokeBadRequestError("Speech-to-text input must not be empty")
        # The synchronous SDK uploader currently uses audio/wav for every file.
        if _detect_audio_type(audio[:64])[0] != "audio.wav":
            raise InvokeBadRequestError("Batch speech-to-text currently requires WAV audio")

        try:
            with TemporaryDirectory() as directory, httpx.Client(timeout=30, follow_redirects=False) as transport:
                path = Path(directory) / "audio.wav"
                path.write_bytes(audio)
                client = SarvamAI(
                    api_subscription_key=credentials["api_key"],
                    headers={"User-Agent": USER_AGENT},
                    timeout=30,
                    follow_redirects=False,
                    httpx_client=transport,
                )
                job = client.speech_to_text_job.create_job(model="saaras:v4", mode="transcribe")
                job.upload_files([str(path)])
                job.start()
                status = job.wait_until_complete(timeout=_BATCH_WAIT_SECONDS)
                results = job.get_file_results()
                if status.job_state.lower() != "completed" or not results["successful"] or results["failed"]:
                    failures = results["failed"]
                    message = failures[0].get("error_message") if failures else None
                    raise InvokeBadRequestError(message or "Sarvam batch transcription failed")

                job.download_outputs(directory)
                with (path.parent / f"{path.name}.json").open(encoding="utf-8") as result:
                    payload = json.load(result)
                transcript = payload.get("transcript") if isinstance(payload, dict) else None
                if not isinstance(transcript, str):
                    raise InvokeBadRequestError("Sarvam returned no transcript")
                return transcript
        except ApiError as error:
            body = error.body
            detail = body.get("error") if isinstance(body, dict) else None
            message = detail.get("message") if isinstance(detail, dict) else None
            if error.status_code is None:
                raise InvokeConnectionError("Sarvam batch API request failed") from error
            self._raise_api_error(error.status_code, message or "Batch transcription request failed")
        except (TimeoutError, httpx.RequestError) as error:
            raise InvokeConnectionError("Sarvam batch transcription request timed out or could not connect") from error
        except (RuntimeError, OSError) as error:
            raise InvokeServerUnavailableError("Could not transfer Sarvam batch audio or results") from error
        except ValueError as error:
            raise InvokeBadRequestError("Sarvam returned an invalid batch transcription result") from error
