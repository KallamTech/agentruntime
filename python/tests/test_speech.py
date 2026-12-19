import json

import httpx
import pytest

from agentruntime.citations import SourceCollector
from agentruntime.host import ToolRequest
from agentruntime.speech import (
    LIST_RECORDINGS,
    TRANSCRIBE,
    TRANSCRIPTION_MODULE,
    VOICE_GUIDANCE,
    DeepgramTranscriber,
    ElevenLabsTranscriber,
    GatewayTranscriber,
    HttpTranscriber,
    Recording,
    gateway_model,
    is_azure_address,
    is_gateway_address,
    is_google_cloud_address,
    key_headers,
    transcriber_for,
    transcription_module,
)

AUDIO = b"RIFF"


def fake_client(status: int, body) -> tuple[list[httpx.Request], httpx.AsyncClient]:
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, content=json.dumps(body).encode())

    return calls, httpx.AsyncClient(transport=httpx.MockTransport(handle))


def form(request: httpx.Request) -> bytes:
    return request.read()


async def test_posts_the_audio_to_a_whisper_cpp_server_and_tidies_the_text():
    calls, client = fake_client(200, {"text": "  Hello,\n this is  Tomas. "})
    ears = HttpTranscriber("whisper.cpp", "http://127.0.0.1:9/secret/", client=client)
    assert await ears.transcribe(AUDIO, language="en") == "Hello, this is Tomas."
    assert str(calls[0].url) == "http://127.0.0.1:9/secret/inference"
    body = form(calls[0])
    assert b'name="response_format"\r\n\r\njson' in body
    assert b'name="temperature"\r\n\r\n0' in body
    assert b'name="language"\r\n\r\nen' in body
    assert b'name="model"' not in body
    assert b'filename="audio.wav"' in body and b"RIFF" in body
    assert "authorization" not in calls[0].headers


async def test_speaks_openais_api_with_a_model_and_a_key():
    calls, client = fake_client(200, {"text": "Hi."})
    ears = HttpTranscriber("openai", "https://stt.example/v1", api_key="k", client=client)
    assert await ears.transcribe(AUDIO, filename="voice.wav") == "Hi."
    assert str(calls[0].url) == "https://stt.example/v1/audio/transcriptions"
    body = form(calls[0])
    assert b'name="model"\r\n\r\nwhisper-1' in body
    assert b'name="language"' not in body
    assert b'filename="voice.wav"' in body
    assert calls[0].headers["authorization"] == "Bearer k"
    custom = HttpTranscriber("openai", "https://stt.example/v1", model="m2", client=client)
    await custom.transcribe(AUDIO)
    assert b'name="model"\r\n\r\nm2' in form(calls[1])


async def test_fails_on_an_error_status_or_an_answer_without_text():
    _, down = fake_client(503, {})
    with pytest.raises(RuntimeError, match="the transcription service answered 503"):
        await HttpTranscriber("whisper.cpp", "http://x", client=down).transcribe(AUDIO)
    for body in ({"error": "x"}, ["x"]):
        _, odd = fake_client(200, body)
        with pytest.raises(RuntimeError, match="the transcription service gave no text"):
            await HttpTranscriber("whisper.cpp", "http://x", client=odd).transcribe(AUDIO)


async def test_opens_its_own_client_without_one(monkeypatch):
    calls, client = fake_client(200, {"text": "Hi."})
    monkeypatch.setattr(httpx, "AsyncClient", lambda: client)
    assert await HttpTranscriber("whisper.cpp", "http://x").transcribe(AUDIO) == "Hi."
    assert len(calls) == 1


class Ears:
    def __init__(self):
        self.heard: list[bytes] = []

    async def transcribe(self, audio, *, filename=None, language=None):
        self.heard.append(audio)
        return "Delivery four days late." if audio else ""


class Shelf:
    def __init__(self, recordings, audio):
        self.recordings = recordings
        self.audios = audio

    async def list(self, configurable):
        return self.recordings

    def audio(self, configurable, id):
        return self.audios.get(id)


def request() -> ToolRequest:
    return ToolRequest(
        configurable={"thread_id": "t"}, store=None, sources=SourceCollector(), effort="thinking"
    )


SHELF = Shelf(
    [Recording("1", "Voicemail from the mill"), Recording("2", "Silence")],
    {"1": AUDIO, "2": b""},
)


def tools(module):
    return {t.name: t for t in module.build(request())}


async def test_lists_the_recordings_and_transcribes_one_marked_with_its_number_and_title():
    ears = Ears()
    found = tools(transcription_module(ears, SHELF))
    assert list(found) == [LIST_RECORDINGS, TRANSCRIBE]
    assert (
        await found[LIST_RECORDINGS].ainvoke({})
        == "Recording 1: Voicemail from the mill\nRecording 2: Silence"
    )
    assert (
        await found[TRANSCRIBE].ainvoke({"recording": 1})
        == "[Recording 1] Voicemail from the mill\nDelivery four days late."
    )
    assert ears.heard[-1] == AUDIO
    assert (
        await found[TRANSCRIBE].ainvoke({"recording": " 2 "})
        == "[Recording 2] Silence\n(nothing could be made out)"
    )
    assert (await found[TRANSCRIBE].ainvoke({"recording": 1.0})).startswith("[Recording 1]")


async def test_refuses_a_recording_that_does_not_exist_or_has_no_audio_and_says_when_there_are_none():
    ears = Ears()
    found = tools(transcription_module(ears, Shelf([Recording("3", "Gone")], {})))
    with pytest.raises(ValueError, match="There is no recording 9."):
        await found[TRANSCRIBE].ainvoke({"recording": "9"})
    with pytest.raises(ValueError, match="There is no recording 3."):
        await found[TRANSCRIBE].ainvoke({"recording": "3"})
    assert ears.heard == []
    none = tools(transcription_module(ears, Shelf([], {})))
    assert await none[LIST_RECORDINGS].ainvoke({}) == "There are no recordings."


def test_is_named_labelled_and_its_tools_may_run_together():
    module = transcription_module(Ears(), SHELF)
    assert module.name == TRANSCRIPTION_MODULE
    assert module.labels[TRANSCRIBE]({"recording": 2}) == "Listening to recording 2"
    assert module.labels[TRANSCRIBE]({"recording": " 2 "}) == "Listening to recording 2"
    assert module.labels[TRANSCRIBE]({}) == "Listening to recording "
    assert module.labels[LIST_RECORDINGS]({}) == "Looking through the recordings"
    assert module.policy.concurrent == {LIST_RECORDINGS, TRANSCRIBE}
    assert module.policy.repeat_free == {LIST_RECORDINGS, TRANSCRIBE}
    assert "read aloud" in VOICE_GUIDANCE


def test_tells_the_service_from_its_address_and_names_gateway_models():
    assert is_gateway_address("https://ai-gateway.vercel.sh/v1")
    assert not is_gateway_address("https://api.openai.com/v1")
    assert not is_gateway_address("not an address")
    assert is_azure_address("https://acme.openai.azure.com/openai/v1")
    vertex = "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi"
    assert is_google_cloud_address(vertex)
    assert is_google_cloud_address("https://us-central1-aiplatform.googleapis.com/v1")
    assert not is_google_cloud_address("https://generativelanguage.googleapis.com/v1beta/openai")
    assert key_headers("https://acme.openai.azure.com/openai/v1", "k") == {"api-key": "k"}
    assert key_headers(vertex, "k") == {"x-goog-api-key": "k"}
    assert key_headers("https://bedrock-mantle.us-east-1.api.aws/v1", "k") == {
        "authorization": "Bearer k"
    }
    assert key_headers(vertex, None) == {}
    assert gateway_model("whisper-1") == "openai/whisper-1"
    assert gateway_model("google/gemini-3.5-transcribe") == "google/gemini-3.5-transcribe"
    kinds = {
        "https://ai-gateway.vercel.sh/v1": GatewayTranscriber,
        "https://api.deepgram.com/v1": DeepgramTranscriber,
        "https://api.elevenlabs.io": ElevenLabsTranscriber,
        "https://api.openai.com/v1": HttpTranscriber,
        "https://acme.openai.azure.com/openai/v1": HttpTranscriber,
    }
    for url, kind in kinds.items():
        assert isinstance(transcriber_for("openai", url, api_key="k"), kind)
    assert isinstance(transcriber_for("whisper.cpp", "http://127.0.0.1:8080"), HttpTranscriber)


async def test_transcribes_through_the_gateway_with_its_own_request():
    calls, client = fake_client(200, {"text": " Hello there. "})
    heard = await GatewayTranscriber(
        "https://ai-gateway.vercel.sh/v1", api_key="gw-1", model="whisper-1", client=client
    ).transcribe(b"\x01\x02\x03", filename="voice.wav")
    assert heard == "Hello there."
    assert str(calls[0].url) == "https://ai-gateway.vercel.sh/v4/ai/transcription-model"
    assert calls[0].headers["authorization"] == "Bearer gw-1"
    assert calls[0].headers["ai-model-id"] == "openai/whisper-1"
    assert json.loads(calls[0].read()) == {"audio": "AQID", "mediaType": "audio/wav"}
    _, refused = fake_client(404, {"error": {"message": "model not found"}})
    with pytest.raises(RuntimeError, match="the Gateway model not found"):
        await GatewayTranscriber(
            "https://ai-gateway.vercel.sh/v1", api_key="k", client=refused
        ).transcribe(b"x")


async def test_asks_deepgram_elevenlabs_and_azure_each_its_own_way():
    calls, client = fake_client(
        200, {"results": {"channels": [{"alternatives": [{"transcript": " Hi. "}]}]}}
    )
    heard = await DeepgramTranscriber(
        "https://api.deepgram.com/v1", api_key="key-1", client=client
    ).transcribe(b"x", filename="a.webm")
    assert heard == "Hi."
    assert str(calls[0].url) == (
        "https://api.deepgram.com/v1/listen?model=nova-3&smart_format=true&detect_language=true"
    )
    assert calls[0].headers["authorization"] == "Token key-1"
    assert calls[0].headers["content-type"] == "audio/webm"

    calls, client = fake_client(200, {"text": "Hello."})
    heard = await ElevenLabsTranscriber(
        "https://api.elevenlabs.io", api_key="key-1", client=client
    ).transcribe(b"x")
    assert heard == "Hello."
    assert str(calls[0].url) == "https://api.elevenlabs.io/v1/speech-to-text"
    assert calls[0].headers["xi-api-key"] == "key-1"
    assert b'name="model_id"' in form(calls[0]) and b"scribe_v1" in form(calls[0])

    calls, client = fake_client(200, {"text": "Hi."})
    await HttpTranscriber(
        "openai", "https://acme.openai.azure.com/openai/v1", api_key="key-1", client=client
    ).transcribe(b"x")
    assert calls[0].headers["api-key"] == "key-1"
    assert "authorization" not in calls[0].headers
