// Speech: turning recorded audio into text (SPEC §29). A `Transcriber` serves both the transcription
// module (the agent listens to recordings the host has) and a host's voice mode (the owner talks).

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { Configurable } from "./context.js";
import { scope } from "./engine-context.js";
import { type EngineTool, ToolPolicy } from "./host.js";
import { ToolModule } from "./modules.js";
import { pyCollapse, pyStrip } from "./py.js";

export const TRANSCRIPTION_MODULE = "transcription";
export const LIST_RECORDINGS = "list_recordings";
export const TRANSCRIBE = "transcribe";

export interface TranscribeOptions {
  /** The file's name, which tells the service its format. */
  filename?: string;
  /** A language code such as `en`; the service detects it when absent. */
  language?: string;
  signal?: AbortSignal;
}

/** Audio in, text out. */
export interface Transcriber {
  transcribe(audio: Uint8Array, options?: TranscribeOptions): Promise<string>;
}

export interface HttpTranscriberOptions {
  /**
   * `whisper.cpp`: a whisper-server, `url` its base (POST `<url>/inference`), as
   * `startWhisper` of @kallamtech/local-ai-stack returns it. `openai`: any service with
   * OpenAI's API, `url` its base (POST `<url>/audio/transcriptions`).
   */
  api: "whisper.cpp" | "openai";
  url: string;
  /** For `openai`: the model, e.g. `whisper-1`. */
  model?: string;
  apiKey?: string;
  /** How long one transcription may take. */
  timeoutMs?: number;
  fetch?: typeof fetch;
}

/** A transcription service over HTTP. */
export class HttpTranscriber implements Transcriber {
  constructor(private readonly options: HttpTranscriberOptions) {}

  async transcribe(audio: Uint8Array, options: TranscribeOptions = {}): Promise<string> {
    const { api, url, model, apiKey } = this.options;
    const form = new FormData();
    form.append("file", new Blob([audio as Uint8Array<ArrayBuffer>]), options.filename ?? "audio.wav");
    form.append("response_format", "json");
    if (options.language) form.append("language", options.language);
    if (api === "openai") form.append("model", model ?? "whisper-1");
    else form.append("temperature", "0");
    const timeout = AbortSignal.timeout(this.options.timeoutMs ?? 1_800_000);
    const response = await (this.options.fetch ?? fetch)(
      `${url.replace(/\/+$/, "")}${api === "openai" ? "/audio/transcriptions" : "/inference"}`,
      {
        method: "POST",
        body: form,
        // Azure OpenAI takes its key in `api-key`; everyone else as a bearer token.
        headers: keyHeaders(url, apiKey),
        signal: options.signal ? AbortSignal.any([options.signal, timeout]) : timeout,
      },
    );
    if (!response.ok) throw new Error(`the transcription service answered ${response.status}`);
    const body = (await response.json()) as { text?: unknown } | null;
    if (typeof body?.text !== "string") throw new Error("the transcription service gave no text");
    return pyCollapse(body.text);
  }
}

/** A cloud transcription service: its address, key and model (SPEC §29.1). */
export type ServiceTranscriberOptions = Omit<HttpTranscriberOptions, "api">;

const GATEWAY_HOST = "ai-gateway.vercel.sh";
const AUDIO_TYPES: Record<string, string> = {
  wav: "audio/wav",
  mp3: "audio/mpeg",
  m4a: "audio/mp4",
  mp4: "audio/mp4",
  webm: "audio/webm",
  ogg: "audio/ogg",
  flac: "audio/flac",
};

function hostOf(address: string): string {
  try {
    return new URL(address).hostname.toLowerCase();
  } catch {
    return "";
  }
}

/** Whether `address` is Azure OpenAI, whose key goes in an `api-key` header. */
export const isAzureAddress = (address: string): boolean =>
  /\.(openai|cognitiveservices)\.azure\.com$/.test(hostOf(address));

/** Whether `address` is Google Cloud's Vertex AI, whose API key goes in an `x-goog-api-key` header. */
export const isGoogleCloudAddress = (address: string): boolean =>
  /(^|-)aiplatform\.googleapis\.com$/.test(hostOf(address));

/**
 * A key as the service at `address` takes it: Azure OpenAI's as `api-key`, Vertex AI's as
 * `x-goog-api-key`, anyone else's as a bearer token; nothing without a key.
 */
export function keyHeaders(address: string, apiKey: string | null | undefined): Record<string, string> {
  if (!apiKey) return {};
  if (isAzureAddress(address)) return { "api-key": apiKey };
  if (isGoogleCloudAddress(address)) return { "x-goog-api-key": apiKey };
  return { authorization: `Bearer ${apiKey}` };
}

/** Whether `address` is Vercel's AI Gateway. */
export const isGatewayAddress = (address: string): boolean => hostOf(address) === GATEWAY_HOST;

/** A model id as the Gateway names it, with its provider: `whisper-1` is OpenAI's. */
export const gatewayModel = (model: string, provider = "openai"): string =>
  model.includes("/") ? model : `${provider}/${model}`;

const audioType = (filename = "audio.wav") => AUDIO_TYPES[filename.split(".").pop()!.toLowerCase()] ?? "audio/wav";
const within = (options: TranscribeOptions, ms = 1_800_000) =>
  options.signal ? AbortSignal.any([options.signal, AbortSignal.timeout(ms)]) : AbortSignal.timeout(ms);
const baseOf = (url: string) => url.replace(/\/+$/, "").replace(/\/v1$/, "");

/** Vercel's AI Gateway: the audio as base64 to its transcription endpoint, the model in a header. */
export class GatewayTranscriber implements Transcriber {
  constructor(private readonly options: ServiceTranscriberOptions) {}

  async transcribe(audio: Uint8Array, options: TranscribeOptions = {}): Promise<string> {
    const response = await (this.options.fetch ?? fetch)(`https://${GATEWAY_HOST}/v4/ai/transcription-model`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${this.options.apiKey ?? ""}`,
        "ai-gateway-protocol-version": "0.0.1",
        "ai-gateway-auth-method": "api-key",
        "ai-transcription-model-specification-version": "4",
        "ai-model-id": gatewayModel(this.options.model ?? "whisper-1"),
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        audio: Buffer.from(audio).toString("base64"),
        mediaType: audioType(options.filename),
        ...(options.language ? { providerOptions: { openai: { language: options.language } } } : {}),
      }),
      signal: within(options, this.options.timeoutMs),
    });
    if (!response.ok) {
      const body = (await response.json().catch(() => ({}))) as { error?: { message?: unknown } | string };
      const said = typeof body.error === "string" ? body.error : body.error?.message;
      throw new Error(`the Gateway ${typeof said === "string" ? said : `answered ${response.status}`}`);
    }
    const body = (await response.json()) as { text?: unknown };
    return typeof body.text === "string" ? pyCollapse(body.text) : "";
  }
}

/** Deepgram: the audio as the body to `/v1/listen`, the model (default `nova-3`) in the query. */
export class DeepgramTranscriber implements Transcriber {
  constructor(private readonly options: ServiceTranscriberOptions) {}

  async transcribe(audio: Uint8Array, options: TranscribeOptions = {}): Promise<string> {
    const model = this.options.model && this.options.model !== "whisper-1" ? this.options.model : "nova-3";
    const query = new URLSearchParams({ model, smart_format: "true" });
    if (options.language) query.set("language", options.language);
    else query.set("detect_language", "true");
    const response = await (this.options.fetch ?? fetch)(`${baseOf(this.options.url)}/v1/listen?${query}`, {
      method: "POST",
      headers: { Authorization: `Token ${this.options.apiKey ?? ""}`, "Content-Type": audioType(options.filename) },
      body: audio as Uint8Array<ArrayBuffer>,
      signal: within(options, this.options.timeoutMs),
    });
    if (!response.ok) throw new Error(`Deepgram answered ${response.status}`);
    const body = (await response.json()) as {
      results?: { channels?: { alternatives?: { transcript?: string }[] }[] };
    };
    return pyCollapse(body.results?.channels?.[0]?.alternatives?.[0]?.transcript ?? "");
  }
}

/** ElevenLabs (Scribe): the audio as a file to `/v1/speech-to-text`, the model (default `scribe_v1`) as `model_id`. */
export class ElevenLabsTranscriber implements Transcriber {
  constructor(private readonly options: ServiceTranscriberOptions) {}

  async transcribe(audio: Uint8Array, options: TranscribeOptions = {}): Promise<string> {
    const form = new FormData();
    form.append("file", new Blob([audio as Uint8Array<ArrayBuffer>]), options.filename ?? "audio.wav");
    form.append(
      "model_id",
      this.options.model && this.options.model !== "whisper-1" ? this.options.model : "scribe_v1",
    );
    if (options.language) form.append("language_code", options.language);
    const response = await (this.options.fetch ?? fetch)(`${baseOf(this.options.url)}/v1/speech-to-text`, {
      method: "POST",
      headers: { "xi-api-key": this.options.apiKey ?? "" },
      body: form,
      signal: within(options, this.options.timeoutMs),
    });
    if (!response.ok) throw new Error(`ElevenLabs answered ${response.status}`);
    const body = (await response.json()) as { text?: unknown };
    return typeof body.text === "string" ? pyCollapse(body.text) : "";
  }
}

/**
 * The transcriber for a service, told from its address alone, so its owner gives an address, a key
 * and a model and never picks a provider (SPEC §29.1): the Gateway, Deepgram and ElevenLabs each
 * their own way, anything else (OpenAI, Azure OpenAI, Groq, a proxy) with OpenAI's API; `whisper.cpp`
 * as it is.
 */
export function transcriberFor(options: HttpTranscriberOptions): Transcriber {
  if (options.api !== "openai") return new HttpTranscriber(options);
  if (isGatewayAddress(options.url)) return new GatewayTranscriber(options);
  const host = hostOf(options.url);
  if (host === "api.deepgram.com") return new DeepgramTranscriber(options);
  if (host === "api.elevenlabs.io") return new ElevenLabsTranscriber(options);
  return new HttpTranscriber(options);
}

/** A recording the agent may listen to. */
export interface Recording {
  id: string;
  title: string;
}

/** The host's recordings: what there is, and each one's audio (a format the transcriber reads). */
export interface Recordings {
  list(configurable: Configurable): Recording[] | Promise<Recording[]>;
  audio(configurable: Configurable, id: string): Uint8Array | null | Promise<Uint8Array | null>;
}

/**
 * The `transcription` module: `list_recordings` and `transcribe`. A transcript is what someone
 * said, so it is outside content: the module leaves the guard to treat `transcribe` as a content tool.
 */
export function transcriptionModule(transcriber: Transcriber, recordings: Recordings): ToolModule {
  const titleOf = async (configurable: Configurable, id: string) =>
    (await recordings.list(configurable)).find((r) => r.id === id)?.title;
  return new ToolModule({
    name: TRANSCRIPTION_MODULE,
    build: (request) => [
      tool(
        async () => {
          const all = await recordings.list(request.configurable);
          return all.length ? all.map((r) => `Recording ${r.id}: ${r.title}`).join("\n") : "There are no recordings.";
        },
        {
          name: LIST_RECORDINGS,
          description: "List the recordings you can listen to, with their numbers.",
          schema: z.object({}),
        },
      ) as unknown as EngineTool,
      tool(
        async ({ recording }: { recording: string | number }) => {
          const id = pyStrip(String(recording));
          const title = await titleOf(request.configurable, id);
          const audio = title === undefined ? null : await recordings.audio(request.configurable, id);
          if (title === undefined || !audio) throw new Error(`There is no recording ${id}.`);
          const text = await transcriber.transcribe(audio, { signal: scope().signal });
          return `[Recording ${id}] ${title}\n${text || "(nothing could be made out)"}`;
        },
        {
          name: TRANSCRIBE,
          description: "Listen to a recording and get back, word for word, what is said in it.",
          schema: z.object({ recording: z.union([z.string(), z.number()]).describe("The recording's number") }),
        },
      ) as unknown as EngineTool,
    ],
    policy: new ToolPolicy({ concurrent: [LIST_RECORDINGS, TRANSCRIBE], repeatFree: [LIST_RECORDINGS, TRANSCRIBE] }),
    labels: {
      [LIST_RECORDINGS]: () => "Looking through the recordings",
      [TRANSCRIBE]: (args) =>
        `Listening to recording ${pyStrip(String((args as { recording?: unknown }).recording ?? ""))}`,
    },
  });
}

/** For a host whose owner talks and listens: the agent's replies are read out. */
export const VOICE_GUIDANCE =
  "The owner talks to you and hears your replies read aloud. Answer in a few short spoken " +
  "sentences: no lists, headings, tables or markdown, no citations in brackets, and amounts and " +
  "dates written as they are said.";
