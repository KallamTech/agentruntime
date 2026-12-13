import { createHash } from "node:crypto";

import { pyStr } from "./py.js";

const MAX_KEYS = 500;

export interface RetrievedItem {
  kind: string;
  label: string;
  refs: number;
  turn: number | null;
}

/**
 * Dedup index of content already retrieved this session: identity only, the content stays in
 * the messages. Saved as `state.retrieved_context` (`{items: [{key, kind, label, refs, turn}]}`).
 */
/** The "already retrieved this session" block the engine appends to the memory context. */
export function formatRetrievedIndex(indexLines: readonly string[] | null | undefined): string {
  if (!indexLines?.length) return "";
  const listing = indexLines.map((line) => `- ${line}`).join("\n");
  return `

## Already retrieved this session

This content has already been fetched and is in the conversation above.
Reference it directly; do NOT fetch it again:

${listing}`;
}

export class RetrievedContext {
  private items = new Map<string, RetrievedItem>();

  static chunkKey(documentId: unknown, page: unknown): string {
    return `document:${pyStr(documentId)}:p:${pyStr(page)}`;
  }

  static summaryKey(documentId: unknown): string {
    return `summary:${pyStr(documentId)}`;
  }

  static webKey(url: unknown): string {
    return `web:${pyStr(url)}`;
  }

  static hashArgs(...parts: unknown[]): string {
    return createHash("sha1")
      .update(parts.map((p) => pyStr(p)).join("|"), "utf8")
      .digest("hex")
      .slice(0, 12);
  }

  seen(key: string): boolean {
    return this.items.has(key);
  }

  /** True when `key` is new (emit the content), false when it was served already (emit a reference). */
  register(key: string, fields: { kind: string; label: string; turn?: number | null }): boolean {
    const item = this.items.get(key);
    if (item) {
      item.refs = Number(item.refs ?? 1) + 1;
      return false;
    }
    this.items.set(key, { kind: fields.kind, label: fields.label, refs: 1, turn: fields.turn ?? null });
    while (this.items.size > MAX_KEYS) this.items.delete(this.items.keys().next().value!);
    return true;
  }

  labels(): Set<string> {
    const out = new Set<string>();
    for (const item of this.items.values()) if (item.label) out.add(String(item.label));
    return out;
  }

  /** Drop the entries with these labels; returns how many went. */
  forgetLabels(labels: Iterable<string>): number {
    const wanted = new Set(labels);
    if (!wanted.size) return 0;
    let gone = 0;
    for (const [key, item] of [...this.items]) {
      if (wanted.has(item.label)) {
        this.items.delete(key);
        gone++;
      }
    }
    return gone;
  }

  retain(keep: (item: RetrievedItem) => boolean): void {
    for (const [key, item] of [...this.items]) if (!keep(item)) this.items.delete(key);
  }

  reference(key: string): string {
    const label = this.items.get(key)?.label || key;
    return `${label}: already retrieved earlier this session; its content is above in the conversation. Do not re-read; use what you have.`;
  }

  indexLines(): string[] {
    return [...this.items.values()].map((it) => `${it.kind}: ${it.label}`);
  }

  static fromState(value: unknown): RetrievedContext {
    const obj = new RetrievedContext();
    if (value && typeof value === "object" && !Array.isArray(value)) {
      const items = (value as Record<string, unknown>).items;
      if (Array.isArray(items)) {
        for (const it of items) {
          if (it && typeof it === "object" && (it as Record<string, unknown>).key) {
            const i = it as Record<string, unknown>;
            obj.items.set(String(i.key), {
              kind: (i.kind as string) || "",
              label: (i.label as string) || "",
              refs: Number(i.refs || 1),
              turn: (i.turn as number | null | undefined) ?? null,
            });
          }
        }
      }
    }
    return obj;
  }

  serialize(): { items: (RetrievedItem & { key: string })[] } {
    return {
      items: [...this.items].map(([key, v]) => ({ key, kind: v.kind, label: v.label, refs: v.refs, turn: v.turn })),
    };
  }

  get size(): number {
    return this.items.size;
  }
}
