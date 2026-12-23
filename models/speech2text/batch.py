"""Batch transcription for recordings the REST endpoint cannot take.

Saaras accepts clips up to 30 seconds over `POST /speech-to-text`. Longer
recordings (up to two hours) go through the job API instead: initiate a job, get
presigned upload URLs, start it, poll until it reaches a terminal state, then
download the per-file outputs.
"""

import time
from collections.abc import Callable
from typing import Any

import requests
from dify_plugin.errors.model import (
    InvokeBadRequestError,
    InvokeServerUnavailableError,
)

from ..common_sarvam import API_ROOT, REQUEST_TIMEOUT

JOB_ROOT = f"{API_ROOT}/speech-to-text/job/v1"

# A two-hour recording can take a while, so the default ceiling is generous.
POLL_INTERVAL = 5.0
POLL_TIMEOUT = 1800.0
_TERMINAL_STATES = frozenset({"Completed", "Failed"})


def extract_transcript(payload: Any) -> str | None:
    """Pull the transcript out of one output file.

    The job API returns JSON per input file. Depending on the mode that JSON
    holds a single `transcript`, a list of segments, or diarized entries, so
    each shape is handled rather than assuming one.
    """
    if isinstance(payload, str):
        return payload or None
    if isinstance(payload, list):
        parts = [extract_transcript(item) for item in payload]
        joined = " ".join(part for part in parts if part)
        return joined or None
    if not isinstance(payload, dict):
        return None

    transcript = payload.get("transcript")
    if isinstance(transcript, str) and transcript.strip():
        return transcript

    for key in ("diarized_transcript", "segments", "results", "outputs"):
        if key in payload:
            nested = extract_transcript(payload[key])
            if nested:
                return nested
    return None


def _output_names(status: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for detail in status.get("job_details") or []:
        for output in detail.get("outputs") or []:
            name = output.get("file_name")
            if isinstance(name, str) and name:
                names.append(name)
    return names


def transcribe_batch(
    *,
    headers: dict[str, str],
    audio: bytes,
    filename: str,
    content_type: str,
    model: str,
    mode: str = "transcribe",
    raise_for_status: Callable[[requests.Response], None],
    poll_interval: float | None = None,
    timeout: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Run one recording through a batch job and return its transcript."""
    poll_interval = POLL_INTERVAL if poll_interval is None else poll_interval
    timeout = POLL_TIMEOUT if timeout is None else timeout
    init = requests.post(
        JOB_ROOT,
        headers=headers,
        json={"job_parameters": {"model": model, "mode": mode}},
        timeout=REQUEST_TIMEOUT,
    )
    raise_for_status(init)
    job_id = init.json().get("job_id")
    if not isinstance(job_id, str) or not job_id:
        raise InvokeBadRequestError("Sarvam returned no job id for the batch job")

    upload = requests.post(
        f"{JOB_ROOT}/upload-files",
        headers=headers,
        json={"job_id": job_id, "files": [filename]},
        timeout=REQUEST_TIMEOUT,
    )
    raise_for_status(upload)
    upload_url = ((upload.json().get("upload_urls") or {}).get(filename) or {}).get("file_url")
    if not isinstance(upload_url, str) or not upload_url:
        raise InvokeBadRequestError("Sarvam returned no upload URL for the batch job")

    # The presigned URL is pre-authorised, so no subscription key is sent with it.
    put = requests.put(
        upload_url,
        data=audio,
        headers={"Content-Type": content_type},
        timeout=REQUEST_TIMEOUT,
    )
    if not put.ok:
        raise InvokeServerUnavailableError(
            f"Uploading audio to Sarvam storage failed with status {put.status_code}"
        )

    start = requests.post(f"{JOB_ROOT}/{job_id}/start", headers=headers, timeout=REQUEST_TIMEOUT)
    raise_for_status(start)

    deadline = clock() + timeout
    status: dict[str, Any] = {}
    while True:
        response = requests.get(
            f"{JOB_ROOT}/{job_id}/status", headers=headers, timeout=REQUEST_TIMEOUT
        )
        raise_for_status(response)
        status = response.json()
        if status.get("job_state") in _TERMINAL_STATES:
            break
        if clock() >= deadline:
            raise InvokeServerUnavailableError(
                f"Sarvam batch job {job_id} did not finish within {int(timeout)}s"
            )
        sleep(poll_interval)

    if status.get("job_state") == "Failed":
        reason = status.get("error_message") or "no reason given"
        raise InvokeBadRequestError(f"Sarvam batch job {job_id} failed: {reason}")

    names = _output_names(status)
    if not names:
        raise InvokeBadRequestError(f"Sarvam batch job {job_id} produced no output files")

    download = requests.post(
        f"{JOB_ROOT}/download-files",
        headers=headers,
        json={"job_id": job_id, "files": names},
        timeout=REQUEST_TIMEOUT,
    )
    raise_for_status(download)
    urls = download.json().get("download_urls") or {}

    transcripts: list[str] = []
    for name in names:
        url = (urls.get(name) or {}).get("file_url")
        if not isinstance(url, str) or not url:
            continue
        result = requests.get(url, timeout=REQUEST_TIMEOUT)
        result.raise_for_status()
        transcript = extract_transcript(result.json())
        if transcript:
            transcripts.append(transcript)

    if not transcripts:
        raise InvokeBadRequestError("Sarvam batch job returned no transcript")
    return " ".join(transcripts)
