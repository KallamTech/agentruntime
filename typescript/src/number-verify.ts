// Numbers in a final answer that no tool output contains (diagnostic only).

import type { BaseMessage } from "@langchain/core/messages";

import { isTool, toolCalls } from "./messages.js";

const NUMBER_TOKEN = /(?<![A-Za-z0-9])[+-]?(?:\d{1,3}(?:[.,\s]\d{3})+(?:[.,]\d+)?|\d+[.,]\d+|\d{4,})%?(?![A-Za-z0-9])/g;

export function canonicalNumber(token: string): string {
  let t = token.replace(/\s/g, "").replace(/%+$/, "");
  let sign = "";
  if (t.startsWith("+") || t.startsWith("-")) {
    sign = t[0]!;
    t = t.slice(1);
  }
  const hasComma = t.includes(",");
  const hasDot = t.includes(".");
  if (hasComma && hasDot) {
    t = t.lastIndexOf(",") > t.lastIndexOf(".") ? t.replace(/\./g, "").replace(/,/g, ".") : t.replace(/,/g, "");
  } else if (hasComma) {
    const after = t.slice(t.lastIndexOf(",") + 1);
    t = after.length === 3 && /^\d+$/.test(t.replace(/,/g, "")) ? t.replace(/,/g, "") : t.replace(/,/g, ".");
  } else if (hasDot) {
    const after = t.slice(t.lastIndexOf(".") + 1);
    if (after.length === 3 && /^\d+$/.test(t.replace(/\./g, ""))) t = t.replace(/\./g, "");
  }
  if (t.includes(".")) t = t.replace(/0+$/, "").replace(/\.+$/, "");
  return t ? `${sign}${t}` : "";
}

function numberTokens(text: string): string[] {
  return text ? [...text.matchAll(NUMBER_TOKEN)].map((m) => m[0]) : [];
}

function toolOutputText(messages: readonly BaseMessage[]): string {
  const parts: string[] = [];
  for (const message of messages) {
    if (!isTool(message)) continue;
    const content: unknown = message.content;
    if (typeof content === "string") parts.push(content);
    else if (Array.isArray(content)) {
      for (const block of content) {
        if (block && typeof block === "object" && (block as Record<string, unknown>).type === "text") {
          parts.push(String((block as Record<string, unknown>).text || ""));
        }
      }
    }
  }
  return parts.join("\n");
}

export interface Unverified {
  token: string;
  canonical: string;
}

/** Number tokens in `answer` whose canonical form no tool output in `messages` contains. */
export function verifyAnswerNumbers(answer: string, messages: readonly BaseMessage[]): Unverified[] {
  if (!answer) return [];
  const haystack = toolOutputText(messages);
  if (!haystack) return [];
  const known = new Set(numberTokens(haystack).map(canonicalNumber));
  known.delete("");
  const seen = new Set<string>();
  const out: Unverified[] = [];
  for (const token of numberTokens(answer)) {
    const key = canonicalNumber(token);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    if (known.has(key)) continue;
    if (/^\d{4}$/.test(key) && Number(key) >= 1900 && Number(key) <= 2099) continue;
    out.push({ token, canonical: key });
  }
  return out;
}

/** Verification of a final answer (a reply without tool calls); empty otherwise. */
export function verifyResponse(response: BaseMessage, messages: readonly BaseMessage[]): Unverified[] {
  if (toolCalls(response).length) return [];
  let content: unknown = response.content ?? "";
  if (Array.isArray(content)) {
    content = content
      .filter((b) => b && typeof b === "object" && (b as Record<string, unknown>).type === "text")
      .map((b) => String((b as Record<string, unknown>).text || ""))
      .join("");
  }
  if (typeof content !== "string") return [];
  return verifyAnswerNumbers(content, messages);
}
