"""Speech services: AssemblyAI (STT) and Murf AI (TTS).

Thin wrappers around the two third-party REST APIs, following the same
plain-function service-module pattern used by rag_test.py / review_loop.py.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

import requests

ASSEMBLYAI_BASE_URL = "https://api.assemblyai.com/v2"
MURF_BASE_URL = "https://api.murf.ai/v1"
DEFAULT_MURF_VOICE_ID = "en-US-natalie"

_POLL_INTERVAL_SECONDS = 3
_POLL_TIMEOUT_SECONDS = 120
_REQUEST_TIMEOUT_SECONDS = 30


class SpeechServiceError(Exception):
    """Raised for any recoverable STT/TTS failure. `status_code` maps to the HTTP response."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def transcribe_audio(audio_bytes: bytes) -> dict[str, Any]:
    """Upload audio to AssemblyAI and transcribe it with automatic language detection.

    The spoken language is preserved (not translated to English).
    Returns {"text": ..., "language_code": ...}.
    """
    api_key = os.getenv("ASSEMBLYAI_API_KEY")
    if not api_key:
        raise SpeechServiceError("Speech-to-text is not configured.", status_code=500)

    headers = {"authorization": api_key}

    try:
        upload_resp = requests.post(
            f"{ASSEMBLYAI_BASE_URL}/upload",
            headers=headers,
            data=audio_bytes,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.Timeout:
        raise SpeechServiceError("Timed out uploading audio to the transcription service.", status_code=504)
    except requests.exceptions.RequestException:
        raise SpeechServiceError("Could not reach the transcription service.", status_code=502)

    if upload_resp.status_code != 200:
        raise SpeechServiceError("Audio upload to the transcription service failed.", status_code=502)

    try:
        upload_url = upload_resp.json()["upload_url"]
    except (ValueError, KeyError):
        raise SpeechServiceError("Unexpected response from the transcription service.", status_code=502)

    try:
        create_resp = requests.post(
            f"{ASSEMBLYAI_BASE_URL}/transcript",
            headers={**headers, "content-type": "application/json"},
            json={"audio_url": upload_url, "language_detection": True},
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.Timeout:
        raise SpeechServiceError("Timed out starting transcription.", status_code=504)
    except requests.exceptions.RequestException:
        raise SpeechServiceError("Could not reach the transcription service.", status_code=502)

    if create_resp.status_code != 200:
        raise SpeechServiceError("Could not start transcription.", status_code=502)

    try:
        transcript_id = create_resp.json()["id"]
    except (ValueError, KeyError):
        raise SpeechServiceError("Unexpected response from the transcription service.", status_code=502)

    poll_url = f"{ASSEMBLYAI_BASE_URL}/transcript/{transcript_id}"
    deadline = time.monotonic() + _POLL_TIMEOUT_SECONDS

    while True:
        try:
            poll_resp = requests.get(poll_url, headers=headers, timeout=_REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.Timeout:
            raise SpeechServiceError("Timed out while checking transcription status.", status_code=504)
        except requests.exceptions.RequestException:
            raise SpeechServiceError("Could not reach the transcription service.", status_code=502)

        if poll_resp.status_code != 200:
            raise SpeechServiceError("Could not check transcription status.", status_code=502)

        try:
            payload = poll_resp.json()
        except ValueError:
            raise SpeechServiceError("Unexpected response from the transcription service.", status_code=502)

        transcript_status = payload.get("status")

        if transcript_status == "completed":
            return {
                "text": payload.get("text") or "",
                "language_code": payload.get("language_code"),
            }

        if transcript_status == "error":
            raise SpeechServiceError("The audio could not be transcribed.", status_code=422)

        if time.monotonic() >= deadline:
            raise SpeechServiceError("Transcription timed out.", status_code=504)

        time.sleep(_POLL_INTERVAL_SECONDS)


def synthesize_speech(text: str, voice_id: Optional[str] = None) -> dict[str, Any]:
    """Send text to Murf AI and return the generated speech info (audio_url + duration)."""
    api_key = os.getenv("MURF_API_KEY")
    if not api_key:
        raise SpeechServiceError("Text-to-speech is not configured.", status_code=500)

    body = {
        "text": text,
        "voiceId": voice_id or DEFAULT_MURF_VOICE_ID,
    }

    try:
        resp = requests.post(
            f"{MURF_BASE_URL}/speech/generate",
            headers={"api-key": api_key, "content-type": "application/json"},
            json=body,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.Timeout:
        raise SpeechServiceError("Timed out generating speech.", status_code=504)
    except requests.exceptions.RequestException:
        raise SpeechServiceError("Could not reach the text-to-speech service.", status_code=502)

    if resp.status_code != 200:
        raise SpeechServiceError("Speech generation failed.", status_code=502)

    try:
        payload = resp.json()
        audio_url = payload["audioFile"]
    except (ValueError, KeyError):
        raise SpeechServiceError("Unexpected response from the text-to-speech service.", status_code=502)

    return {
        "audio_url": audio_url,
        "audio_length_seconds": payload.get("audioLengthInSeconds"),
    }
