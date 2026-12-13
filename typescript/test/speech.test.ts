import { describe, expect, it } from "vitest";

import { withScope } from "../src/engine-context.js";
import type { ToolRequest } from "../src/host.js";
import {
  DeepgramTranscriber,
  ElevenLabsTranscriber,
  GatewayTranscriber,
  gatewayModel,
  HttpTranscriber,
  isAzureAddress,
  isGatewayAddress,
  isGoogleCloudAddress,
  keyHeaders,
  transcriberFor,
  LIST_RECORDINGS,
  TRANSCRIBE,
  type Transcriber,
  TRANSCRIPTION_MODULE,
  transcriptionModule,
  VOICE_GUIDANCE,
} from "../src/speech.js";

const AUDIO = new Uint8Array([82, 73, 70, 70]);

function fakeFetch(status: number, body: unknown) {
  const calls: { url: string; init: RequestInit }[] = [];
  const fetch = (url: string | URL | Request, init?: RequestInit) => {
    calls.push({ url: String(url), init: init! });
    return Promise.resolve(new Response(JSON.stringify(body), { status }));
  };
  return { calls, fetch: fetch as typeof globalThis.fetch };
}

describe("HttpTranscriber", () => {
  it("posts the audio to a whisper.cpp server and tidies the text", async () => {
    const { calls, fetch } = fakeFetch(200, { text: "  Hello,\n this is  Tomas. " });
    const ears = new HttpTranscriber({ api: "whisper.cpp", url: "http://127.0.0.1:9/secret/", fetch });
    expect(await ears.transcribe(AUDIO, { language: "en" })).toBe("Hello, this is Tomas.");
    expect(calls[0]!.url).toBe("http://127.0.0.1:9/secret/inference");
    const form = calls[0]!.init.body as FormData;
    expect(form.get("response_format")).toBe("json");
    expect(form.get("temperature")).toBe("0");
    expect(form.get("language")).toBe("en");
    expect(form.get("model")).toBeNull();
    expect((form.get("file") as File).name).toBe("audio.wav");
    expect((form.get("file") as File).size).toBe(4);
    expect(calls[0]!.init.headers).toEqual({});
  });

  it("speaks OpenAI's API with a model and a key", async () => {
    const { calls, fetch } = fakeFetch(200, { text: "Hi." });
    const ears = new HttpTranscriber({ api: "openai", url: "https://stt.example/v1", apiKey: "k", fetch });
    const signal = new AbortController().signal;
    expect(await ears.transcribe(AUDIO, { filename: "voice.wav", signal })).toBe("Hi.");
    expect(calls[0]!.url).toBe("https://stt.example/v1/audio/transcriptions");
    const form = calls[0]!.init.body as FormData;
    expect(form.get("model")).toBe("whisper-1");
    expect(form.get("language")).toBeNull();
    expect((form.get("file") as File).name).toBe("voice.wav");
    expect(calls[0]!.init.headers).toEqual({ authorization: "Bearer k" });
    const custom = new HttpTranscriber({ api: "openai", url: "https://stt.example/v1", model: "m2", fetch });
    await custom.transcribe(AUDIO);
    expect((calls[1]!.init.body as FormData).get("model")).toBe("m2");
  });

  it("fails on an error status or an answer without text", async () => {
    const down = new HttpTranscriber({ api: "whisper.cpp", url: "http://x", fetch: fakeFetch(503, {}).fetch });
    await expect(down.transcribe(AUDIO)).rejects.toThrow("the transcription service answered 503");
    const odd = new HttpTranscriber({
      api: "whisper.cpp",
      url: "http://x",
      fetch: fakeFetch(200, { error: "x" }).fetch,
    });
    await expect(odd.transcribe(AUDIO)).rejects.toThrow("the transcription service gave no text");
    const empty = new HttpTranscriber({ api: "whisper.cpp", url: "http://x", fetch: fakeFetch(200, null).fetch });
    await expect(empty.transcribe(AUDIO)).rejects.toThrow("the transcription service gave no text");
  });
});

describe("the transcription module", () => {
  const heard: Uint8Array[] = [];
  const ears: Transcriber = {
    transcribe: (audio) => {
      heard.push(audio);
      return Promise.resolve(audio.length ? "Delivery four days late." : "");
    },
  };
  const recordings = (
    list = [
      { id: "1", title: "Voicemail from the mill" },
      { id: "2", title: "Silence" },
    ],
  ) => ({
    list: () => list,
    audio: (_c: unknown, id: string) => (id === "1" ? AUDIO : id === "2" ? new Uint8Array() : null),
  });
  const request = { configurable: { thread_id: "t" } } as unknown as ToolRequest;
  const tools = async (module = transcriptionModule(ears, recordings())) =>
    Object.fromEntries((await module.build(request)).map((t) => [t.name, t]));
  const call = (tool: { invoke: (input: unknown) => Promise<unknown> }, input: unknown) =>
    withScope({}, () => tool.invoke(input));

  it("lists the recordings and transcribes one, marked with its number and title", async () => {
    const found = await tools();
    expect(Object.keys(found)).toEqual([LIST_RECORDINGS, TRANSCRIBE]);
    expect(await call(found[LIST_RECORDINGS]!, {})).toBe("Recording 1: Voicemail from the mill\nRecording 2: Silence");
    expect(await call(found[TRANSCRIBE]!, { recording: 1 })).toBe(
      "[Recording 1] Voicemail from the mill\nDelivery four days late.",
    );
    expect(heard.at(-1)).toBe(AUDIO);
    expect(await call(found[TRANSCRIBE]!, { recording: " 2 " })).toBe(
      "[Recording 2] Silence\n(nothing could be made out)",
    );
  });

  it("refuses a recording that does not exist or has no audio, and says when there are none", async () => {
    const found = await tools(
      transcriptionModule(ears, {
        list: () => [{ id: "3", title: "Gone" }],
        audio: () => null,
      }),
    );
    await expect(call(found[TRANSCRIBE]!, { recording: "9" })).rejects.toThrow("There is no recording 9.");
    await expect(call(found[TRANSCRIBE]!, { recording: "3" })).rejects.toThrow("There is no recording 3.");
    const none = await tools(transcriptionModule(ears, recordings([])));
    expect(await call(none[LIST_RECORDINGS]!, {})).toBe("There are no recordings.");
  });

  it("is named, labelled, and its tools may run together", () => {
    const module = transcriptionModule(ears, recordings());
    expect(module.name).toBe(TRANSCRIPTION_MODULE);
    expect(module.labels[TRANSCRIBE]!({ recording: 2 })).toBe("Listening to recording 2");
    expect(module.labels[LIST_RECORDINGS]!({})).toBe("Looking through the recordings");
    expect([...module.policy.concurrent].sort()).toEqual([LIST_RECORDINGS, TRANSCRIBE]);
    expect(VOICE_GUIDANCE).toContain("read aloud");
  });
});

/** A fetch that records what it was asked and answers `reply`. */
function recording(reply: unknown, status = 200) {
  const asked: { url: string; init: RequestInit }[] = [];
  const fetcher = ((url: string, init: RequestInit) => {
    asked.push({ url, init });
    return Promise.resolve(new Response(JSON.stringify(reply), { status }));
  }) as unknown as typeof fetch;
  return { asked, fetcher };
}

describe("transcription services, told from their address", () => {
  it("knows the Gateway by its address, and names models with their provider", () => {
    expect(isGatewayAddress("https://ai-gateway.vercel.sh/v1")).toBe(true);
    expect(isGatewayAddress("https://api.openai.com/v1")).toBe(false);
    expect(isGatewayAddress("not an address")).toBe(false);
    expect(gatewayModel("whisper-1")).toBe("openai/whisper-1");
    expect(gatewayModel("google/gemini-3.5-transcribe")).toBe("google/gemini-3.5-transcribe");
    expect(transcriberFor({ api: "openai", url: "https://ai-gateway.vercel.sh/v1", apiKey: "k" })).toBeInstanceOf(
      GatewayTranscriber,
    );
    expect(transcriberFor({ api: "openai", url: "https://api.openai.com/v1", apiKey: "k" })).toBeInstanceOf(
      HttpTranscriber,
    );
  });

  it("transcribes with the Gateway's own request: the audio as base64, the model in a header", async () => {
    const { asked, fetcher } = recording({ text: " Hello there. " });
    const heard = await new GatewayTranscriber({
      url: "https://ai-gateway.vercel.sh/v1",
      apiKey: "gw-1",
      model: "whisper-1",
      fetch: fetcher,
    }).transcribe(new Uint8Array([1, 2, 3]), { filename: "voice.wav" });
    expect(heard).toBe("Hello there.");
    expect(asked[0]!.url).toBe("https://ai-gateway.vercel.sh/v4/ai/transcription-model");
    const headers = asked[0]!.init.headers as Record<string, string>;
    expect(headers).toMatchObject({ Authorization: "Bearer gw-1", "ai-model-id": "openai/whisper-1" });
    expect(JSON.parse(String(asked[0]!.init.body))).toEqual({ audio: "AQID", mediaType: "audio/wav" });

    const refused = recording({ error: { message: "model not found" } }, 404);
    await expect(
      new GatewayTranscriber({
        url: "https://ai-gateway.vercel.sh/v1",
        apiKey: "k",
        fetch: refused.fetcher,
      }).transcribe(new Uint8Array([1])),
    ).rejects.toThrow("the Gateway model not found");
  });

  it("asks Azure, Deepgram and ElevenLabs each its own way, told from the address alone", async () => {
    const ears = (url: string) => ({ api: "openai" as const, url, apiKey: "key-1" });
    expect(transcriberFor(ears("https://api.deepgram.com/v1"))).toBeInstanceOf(DeepgramTranscriber);
    expect(transcriberFor(ears("https://api.elevenlabs.io/v1"))).toBeInstanceOf(ElevenLabsTranscriber);
    expect(isAzureAddress("https://acme.openai.azure.com/openai/v1")).toBe(true);
    expect(isAzureAddress("https://api.openai.com/v1")).toBe(false);
    // Each service's key as it takes it: Azure's, Vertex AI's, everyone else's as a bearer token.
    const vertex = "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi";
    expect(isGoogleCloudAddress(vertex)).toBe(true);
    expect(isGoogleCloudAddress("https://us-central1-aiplatform.googleapis.com/v1")).toBe(true);
    expect(isGoogleCloudAddress("https://generativelanguage.googleapis.com/v1beta/openai")).toBe(false);
    expect(keyHeaders("https://acme.openai.azure.com/openai/v1", "k")).toEqual({ "api-key": "k" });
    expect(keyHeaders(vertex, "k")).toEqual({ "x-goog-api-key": "k" });
    expect(keyHeaders("https://bedrock-mantle.us-east-1.api.aws/v1", "k")).toEqual({ authorization: "Bearer k" });
    expect(keyHeaders(vertex, "")).toEqual({});

    const deepgram = recording({ results: { channels: [{ alternatives: [{ transcript: " Hi. " }] }] } });
    expect(
      await new DeepgramTranscriber({ ...ears("https://api.deepgram.com/v1"), fetch: deepgram.fetcher }).transcribe(
        new Uint8Array([1]),
        { filename: "a.webm" },
      ),
    ).toBe("Hi.");
    expect(deepgram.asked[0]!.url).toBe(
      "https://api.deepgram.com/v1/listen?model=nova-3&smart_format=true&detect_language=true",
    );
    expect(deepgram.asked[0]!.init.headers).toEqual({ Authorization: "Token key-1", "Content-Type": "audio/webm" });

    const eleven = recording({ text: "Hello." });
    expect(
      await new ElevenLabsTranscriber({ ...ears("https://api.elevenlabs.io"), fetch: eleven.fetcher }).transcribe(
        new Uint8Array([1]),
      ),
    ).toBe("Hello.");
    expect(eleven.asked[0]!.url).toBe("https://api.elevenlabs.io/v1/speech-to-text");
    expect(eleven.asked[0]!.init.headers).toEqual({ "xi-api-key": "key-1" });
    expect((eleven.asked[0]!.init.body as FormData).get("model_id")).toBe("scribe_v1");

    // Azure: OpenAI's API, the key in its own header.
    const azure = recording({ text: "Hi." });
    await new HttpTranscriber({ ...ears("https://acme.openai.azure.com/openai/v1"), fetch: azure.fetcher }).transcribe(
      new Uint8Array([1]),
    );
    expect(azure.asked[0]!.init.headers).toEqual({ "api-key": "key-1" });
  });
});
