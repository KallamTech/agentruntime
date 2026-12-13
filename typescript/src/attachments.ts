// Chat attachments inlined into the user message each was sent with, the same way every call.

import type { BaseMessage } from "@langchain/core/messages";

import { log } from "./log.js";
import { copyMessage, isHuman } from "./messages.js";
import { PY_SPACE, pyLen, pyStr, pyStrip } from "./py.js";

export const TEXT_KINDS = ["pdf", "docx", "xlsx", "csv", "text"];
const KINDS = [...TEXT_KINDS, "image"];
const TAG = new RegExp(`<([${PY_SPACE}]*/?[${PY_SPACE}]*attachment)`, "gi");

/** `text` with anything that would open or close an attachment block defused. */
export function fence(text: string): string {
  return text.replace(TAG, "&lt;$1");
}

function size(entry: Payload): number {
  let n = pyLen(String(entry.parsed_text || "")) + String(entry.b64 || "").length;
  for (const page of (entry.images as { b64?: string }[] | undefined) ?? []) n += String(page.b64 || "").length;
  return n;
}

type Payload = Record<string, unknown>;

/** An OpenAI-style `image_url` part with a base64 data URL. */
export function imageBlock(b64: string, mediaType: string): Record<string, unknown> {
  return { type: "image_url", image_url: { url: `data:${mediaType};base64,${b64}`, detail: "auto" } };
}

function escape(value: unknown): string {
  return (value ? pyStr(value) : "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#x27;");
}

/** The text briefing and image parts for `loaded` payloads (each with its `att`). */
export function render(loaded: Payload[], vision: boolean): [string, Record<string, unknown>[]] {
  const texts: string[] = [];
  const images: Record<string, unknown>[] = [];
  for (const entry of loaded) {
    const att = entry.att as Payload;
    const kind = String(entry.kind);
    const attrs = `id="${escape(att.id)}" kind="${escape(kind)}" filename="${escape(att.filename)}"`;
    if (TEXT_KINDS.includes(kind)) {
      const body = pyStrip(String(entry.parsed_text || ""));
      texts.push(
        body
          ? `<attachment ${attrs}>\n${fence(body)}\n</attachment>`
          : `<attachment ${attrs} unavailable="true" reason="no extractable text" />`,
      );
    } else if (kind === "pdf_scanned") {
      if (entry.unavailable) {
        const reason = !vision ? "scanned PDF and current model has no vision" : "scanned PDF could not be rendered";
        texts.push(`<attachment ${attrs} unavailable="true" reason="${escape(reason)}" />`);
        continue;
      }
      const pages = (entry.images as { b64: string; media_type: string }[] | undefined) ?? [];
      const total = (entry.total_pages as number | undefined) || pages.length;
      const note = `scanned PDF, ${pages.length} of ${total} pages rendered as images`;
      texts.push(`<attachment ${attrs} note="${escape(note)}" />`);
      for (const page of pages) images.push(imageBlock(page.b64, page.media_type));
    } else if (kind === "image") {
      if (entry.unavailable) {
        const reason = !vision ? "current model has no vision" : "image bytes could not be loaded";
        texts.push(`<attachment ${attrs} unavailable="true" reason="${escape(reason)}" />`);
        continue;
      }
      texts.push(`<attachment ${attrs} />`);
      images.push(imageBlock(entry.b64 as string, entry.media_type as string));
    }
  }
  return [texts.join("\n"), images];
}

export function withAttachments(
  message: BaseMessage,
  briefing: string,
  images: Record<string, unknown>[],
): BaseMessage {
  const content: unknown = message.content;
  let next: unknown;
  if (images.length) {
    const blocks: unknown[] = briefing ? [{ type: "text", text: briefing }] : [];
    blocks.push(...images);
    if (Array.isArray(content)) blocks.push(...(content as unknown[]));
    else if (content) blocks.push({ type: "text", text: content });
    next = blocks;
  } else if (Array.isArray(content)) {
    next = [{ type: "text", text: briefing }, ...(content as unknown[])];
  } else {
    next = [briefing, ...(content ? [content as string] : [])].join("\n\n");
  }
  return copyMessage(message, { content: next as never });
}

/**
 * Inlines attachments with `load(attachment, vision)`, keeping the latest `kept` payloads and no
 * more than `keptChars` characters of them.
 */
export class Attachments {
  private readonly payloads = new Map<string, Payload>();
  private chars = 0;

  constructor(
    readonly load: (attachment: Payload, vision: boolean) => Promise<Payload | null>,
    readonly kept = 16,
    readonly keptChars = 64 * 1024 * 1024,
  ) {}

  private async cached(att: Payload, vision: boolean): Promise<Payload | null> {
    const key = JSON.stringify([pyStr(att.id), vision]);
    const hit = this.payloads.get(key);
    if (hit) {
      this.payloads.delete(key);
      this.payloads.set(key, hit);
      return hit;
    }
    let loaded: Payload | null;
    try {
      loaded = await this.load(att, vision);
    } catch (error) {
      log.error(`attachment ${pyStr(att.id)} could not be loaded`, error);
      return null;
    }
    if (!loaded) return null;
    const entry: Payload = { ...loaded, att };
    const n = size(entry);
    if (!entry.retry && n <= this.keptChars) {
      this.payloads.set(key, entry);
      this.chars += n;
      while (this.payloads.size > this.kept || this.chars > this.keptChars) {
        const oldest = this.payloads.keys().next().value!;
        this.chars -= size(this.payloads.get(oldest)!);
        this.payloads.delete(oldest);
      }
    }
    return entry;
  }

  /** `messages` with each attachment in the user message it was sent with. */
  async inline(messages: BaseMessage[], attachments: Payload[], vision: boolean): Promise<BaseMessage[]> {
    const humans = messages.flatMap((m, i) => (isHuman(m) ? [i] : []));
    if (!attachments?.length || !humans.length) return messages;
    const byMessage = new Map<string, number>();
    for (const i of humans) {
      const id = (messages[i]!.additional_kwargs as Record<string, unknown> | undefined)?.message_id;
      if (id && !byMessage.has(pyStr(id))) byMessage.set(pyStr(id), i);
    }
    const placed = new Map<number, Payload[]>();
    for (const att of attachments) {
      if (!KINDS.includes(String(att.kind || "").toLowerCase()) || !att.id) continue;
      const index = byMessage.get(pyStr(att.message_id || "")) ?? humans[0]!;
      placed.set(index, [...(placed.get(index) ?? []), att]);
    }
    const out = [...messages];
    for (const [index, atts] of placed) {
      const found = await Promise.all(atts.map((a) => this.cached(a, vision)));
      const [briefing, images] = render(
        found.filter((e): e is Payload => e !== null),
        vision,
      );
      if (briefing || images.length) out[index] = withAttachments(out[index]!, briefing, images);
    }
    return out;
  }
}
