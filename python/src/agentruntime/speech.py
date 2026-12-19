"""Speech: turning recorded audio into text (SPEC §29).

A ``Transcriber`` serves both the transcription module (the agent listens to
recordings the host has) and a host's voice mode (the owner talks).
"""

from __future__ import annotations

import base64
import inspect
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Literal, Mapping, Protocol, Sequence
from urllib.parse import urlsplit

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agentruntime.host import ToolPolicy, ToolRequest
from agentruntime.modules import ToolModule

if TYPE_CHECKING:
    import httpx

TRANSCRIPTION_MODULE = "transcription"
LIST_RECORDINGS = "list_recordings"
TRANSCRIBE = "transcribe"

VOICE_GUIDANCE = (
    "The owner talks to you and hears your replies read aloud. Answer in a few short spoken "
    "sentences: no lists, headings, tables or markdown, no citations in brackets, and amounts and "
    "dates written as they are said."
)


class Transcriber(Protocol):
    """Audio in, text out. ``filename`` tells the service the format; ``language`` is a code
    such as ``en``, detected by the service when absent."""

    async def transcribe(
        self, audio: bytes, *, filename: str | None = None, language: str | None = None
    ) -> str: ...


class HttpTranscriber:
    """A transcription service over HTTP.

    ``api="whisper.cpp"``: a whisper-server, ``url`` its base (POST ``<url>/inference``).
    ``api="openai"``: any service with OpenAI's API, ``url`` its base
    (POST ``<url>/audio/transcriptions``), with ``model`` (default ``whisper-1``).
    Needs httpx (the ``speech`` extra).
    """

    def __init__(
        self,
        api: Literal["whisper.cpp", "openai"],
        url: str,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 1800.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api = api
        self.url = url
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.client = client

    async def transcribe(
        self, audio: bytes, *, filename: str | None = None, language: str | None = None
    ) -> str:
        import httpx

        data = {"response_format": "json"}
        if language:
            data["language"] = language
        if self.api == "openai":
            data["model"] = self.model or "whisper-1"
        else:
            data["temperature"] = "0"
        path = "/audio/transcriptions" if self.api == "openai" else "/inference"
        request = {
            "url": self.url.rstrip("/") + path,
            "data": data,
            "files": {"file": (filename or "audio.wav", audio, "application/octet-stream")},
            # Azure OpenAI and Vertex AI take their keys in headers of their own.
            "headers": key_headers(self.url, self.api_key),
            "timeout": self.timeout_seconds,
        }
        if self.client is not None:
            response = await self.client.post(**request)
        else:
            async with httpx.AsyncClient() as client:
                response = await client.post(**request)
        if not response.is_success:
            raise RuntimeError(f"the transcription service answered {response.status_code}")
        body = response.json()
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            raise RuntimeError("the transcription service gave no text")
        return " ".join(text.split())


_GATEWAY_HOST = "ai-gateway.vercel.sh"
_AUDIO_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
    "mp4": "audio/mp4",
    "webm": "audio/webm",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
}


def _host(address: str) -> str:
    try:
        return (urlsplit(address).hostname or "").lower()
    except ValueError:
        return ""


def is_azure_address(address: str) -> bool:
    """Whether ``address`` is Azure OpenAI, whose key goes in an ``api-key`` header."""
    return re.search(r"\.(openai|cognitiveservices)\.azure\.com$", _host(address)) is not None


def is_google_cloud_address(address: str) -> bool:
    """Whether ``address`` is Google Cloud's Vertex AI, whose API key goes in ``x-goog-api-key``."""
    return re.search(r"(^|-)aiplatform\.googleapis\.com$", _host(address)) is not None


def key_headers(address: str, api_key: str | None) -> dict[str, str]:
    """A key as the service at ``address`` takes it: Azure OpenAI's as ``api-key``, Vertex AI's as
    ``x-goog-api-key``, anyone else's as a bearer token; nothing without a key."""
    if not api_key:
        return {}
    if is_azure_address(address):
        return {"api-key": api_key}
    if is_google_cloud_address(address):
        return {"x-goog-api-key": api_key}
    return {"authorization": f"Bearer {api_key}"}


def is_gateway_address(address: str) -> bool:
    """Whether ``address`` is Vercel's AI Gateway."""
    return _host(address) == _GATEWAY_HOST


def gateway_model(model: str, provider: str = "openai") -> str:
    """A model id as the Gateway names it, with its provider: ``whisper-1`` is OpenAI's."""
    return model if "/" in model else f"{provider}/{model}"


def _audio_type(filename: str | None) -> str:
    return _AUDIO_TYPES.get((filename or "audio.wav").rsplit(".", 1)[-1].lower(), "audio/wav")


def _base(url: str) -> str:
    url = url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


class _ServiceTranscriber:
    """A cloud transcription service: its address, key and model (SPEC §29.1). Needs httpx."""

    def __init__(
        self,
        url: str,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 1800.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = url
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.client = client

    async def _post(self, **request: Any) -> httpx.Response:
        import httpx

        request["timeout"] = self.timeout_seconds
        if self.client is not None:
            return await self.client.post(**request)
        async with httpx.AsyncClient() as client:
            return await client.post(**request)


class GatewayTranscriber(_ServiceTranscriber):
    """Vercel's AI Gateway: the audio as base64 to its transcription endpoint, the model in a header."""

    async def transcribe(
        self, audio: bytes, *, filename: str | None = None, language: str | None = None
    ) -> str:
        body: dict[str, Any] = {
            "audio": base64.b64encode(audio).decode(),
            "mediaType": _audio_type(filename),
        }
        if language:
            body["providerOptions"] = {"openai": {"language": language}}
        response = await self._post(
            url=f"https://{_GATEWAY_HOST}/v4/ai/transcription-model",
            headers={
                "Authorization": f"Bearer {self.api_key or ''}",
                "ai-gateway-protocol-version": "0.0.1",
                "ai-gateway-auth-method": "api-key",
                "ai-transcription-model-specification-version": "4",
                "ai-model-id": gateway_model(self.model or "whisper-1"),
                "Content-Type": "application/json",
            },
            content=json.dumps(body),
        )
        if not response.is_success:
            try:
                error = response.json().get("error")
            except ValueError:
                error = None
            said = (
                error
                if isinstance(error, str)
                else (error or {}).get("message")
                if isinstance(error, dict)
                else None
            )
            raise RuntimeError(
                f"the Gateway {said if isinstance(said, str) else f'answered {response.status_code}'}"
            )
        text = response.json().get("text")
        return " ".join(text.split()) if isinstance(text, str) else ""


class DeepgramTranscriber(_ServiceTranscriber):
    """Deepgram: the audio as the body to ``/v1/listen``, the model (default ``nova-3``) in the query."""

    async def transcribe(
        self, audio: bytes, *, filename: str | None = None, language: str | None = None
    ) -> str:
        model = self.model if self.model and self.model != "whisper-1" else "nova-3"
        params = {"model": model, "smart_format": "true"}
        if language:
            params["language"] = language
        else:
            params["detect_language"] = "true"
        response = await self._post(
            url=f"{_base(self.url)}/v1/listen",
            params=params,
            headers={
                "Authorization": f"Token {self.api_key or ''}",
                "Content-Type": _audio_type(filename),
            },
            content=audio,
        )
        if not response.is_success:
            raise RuntimeError(f"Deepgram answered {response.status_code}")
        try:
            text = response.json()["results"]["channels"][0]["alternatives"][0]["transcript"]
        except (KeyError, IndexError, TypeError):
            text = ""
        return " ".join(str(text).split())


class ElevenLabsTranscriber(_ServiceTranscriber):
    """ElevenLabs (Scribe): the audio as a file to ``/v1/speech-to-text``, the model (default
    ``scribe_v1``) as ``model_id``."""

    async def transcribe(
        self, audio: bytes, *, filename: str | None = None, language: str | None = None
    ) -> str:
        data = {"model_id": self.model if self.model and self.model != "whisper-1" else "scribe_v1"}
        if language:
            data["language_code"] = language
        response = await self._post(
            url=f"{_base(self.url)}/v1/speech-to-text",
            headers={"xi-api-key": self.api_key or ""},
            data=data,
            files={"file": (filename or "audio.wav", audio, "application/octet-stream")},
        )
        if not response.is_success:
            raise RuntimeError(f"ElevenLabs answered {response.status_code}")
        text = response.json().get("text")
        return " ".join(text.split()) if isinstance(text, str) else ""


def transcriber_for(
    api: Literal["whisper.cpp", "openai"],
    url: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 1800.0,
    client: httpx.AsyncClient | None = None,
) -> Transcriber:
    """The transcriber for a service, told from its address alone (SPEC §29.1): the Gateway,
    Deepgram and ElevenLabs each their own way, anything else (OpenAI, Azure OpenAI, Groq, a proxy)
    with OpenAI's API; ``whisper.cpp`` as it is."""
    options = {
        "model": model,
        "api_key": api_key,
        "timeout_seconds": timeout_seconds,
        "client": client,
    }
    if api == "openai":
        host = _host(url)
        if host == _GATEWAY_HOST:
            return GatewayTranscriber(url, **options)
        if host == "api.deepgram.com":
            return DeepgramTranscriber(url, **options)
        if host == "api.elevenlabs.io":
            return ElevenLabsTranscriber(url, **options)
    return HttpTranscriber(api, url, **options)


@dataclass(frozen=True)
class Recording:
    """A recording the agent may listen to."""

    id: str
    title: str


class Recordings(Protocol):
    """The host's recordings: what there is, and each one's audio (a format the transcriber
    reads). Either method may be async."""

    def list(
        self, configurable: Mapping[str, Any]
    ) -> Sequence[Recording] | Awaitable[Sequence[Recording]]: ...

    def audio(
        self, configurable: Mapping[str, Any], id: str
    ) -> bytes | None | Awaitable[bytes | None]: ...


async def _value(result: Any) -> Any:
    return await result if inspect.isawaitable(result) else result


def _number(value: Any) -> str:
    """A recording's number as TypeScript's ``String`` writes it (``2.0`` is ``2``)."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


class _ListArgs(BaseModel):
    pass


class _TranscribeArgs(BaseModel):
    recording: str | int | float = Field(description="The recording's number")


def transcription_module(transcriber: Transcriber, recordings: Recordings) -> ToolModule:
    """The ``transcription`` module: ``list_recordings`` and ``transcribe``.

    A transcript is what someone said, so it is outside content: the module leaves the guard to
    treat ``transcribe`` as a content tool.
    """

    def build(request: ToolRequest) -> list[StructuredTool]:
        configurable = request.configurable

        async def list_recordings() -> str:
            found = await _value(recordings.list(configurable))
            if not found:
                return "There are no recordings."
            return "\n".join(f"Recording {r.id}: {r.title}" for r in found)

        async def transcribe(recording: str | int | float) -> str:
            id = _number(recording).strip()
            found = await _value(recordings.list(configurable))
            title = next((r.title for r in found if r.id == id), None)
            audio = None if title is None else await _value(recordings.audio(configurable, id))
            if title is None or audio is None:
                raise ValueError(f"There is no recording {id}.")
            text = await transcriber.transcribe(audio)
            return f"[Recording {id}] {title}\n{text or '(nothing could be made out)'}"

        return [
            StructuredTool.from_function(
                coroutine=list_recordings,
                name=LIST_RECORDINGS,
                description="List the recordings you can listen to, with their numbers.",
                args_schema=_ListArgs,
            ),
            StructuredTool.from_function(
                coroutine=transcribe,
                name=TRANSCRIBE,
                description="Listen to a recording and get back, word for word, what is said in it.",
                args_schema=_TranscribeArgs,
            ),
        ]

    both = frozenset({LIST_RECORDINGS, TRANSCRIBE})
    return ToolModule(
        name=TRANSCRIPTION_MODULE,
        build=build,
        policy=ToolPolicy(concurrent=both, repeat_free=both),
        labels={
            LIST_RECORDINGS: lambda args: "Looking through the recordings",
            TRANSCRIBE: lambda args: (
                f"Listening to recording {_number((args or {}).get('recording')).strip()}"
            ),
        },
    )


__all__ = [
    "LIST_RECORDINGS",
    "TRANSCRIBE",
    "TRANSCRIPTION_MODULE",
    "VOICE_GUIDANCE",
    "HttpTranscriber",
    "Recording",
    "Recordings",
    "Transcriber",
    "transcription_module",
]
