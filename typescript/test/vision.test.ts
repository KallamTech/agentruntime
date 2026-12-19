import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { AIMessage } from "@langchain/core/messages";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { AuxModel } from "../src/aux-model.js";
import { CitationFormat, SourceCollector } from "../src/citations.js";
import type { Configurable } from "../src/context.js";
import { PageIndex } from "../src/search.js";
import { ScriptedChatModel, StaticModels } from "../src/testing.js";
import {
  imageType,
  LOOK_INSTRUCTIONS,
  type PageImage,
  PageReader,
  READ_PAGE_IMAGES,
  READ_PAGE_VISUALS,
  TRANSCRIBE_INSTRUCTIONS,
  VisionError,
  visionModule,
  VISUALS_LIMIT,
  SqliteVisualStore,
} from "../src/vision.js";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "agentruntime-vision-"));
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

function aux(...replies: (string | Error)[]) {
  const model = new ScriptedChatModel({ responses: replies.map((r) => (r instanceof Error ? r : new AIMessage(r))) });
  return { model, aux: new AuxModel({ models: new StaticModels(model), modelId: "aux" }) };
}

const PNG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const png = (page: number, body = "x"): PageImage => ({ page, data: Uint8Array.from([...PNG, ...Buffer.from(body)]) });

async function build(module: ReturnType<typeof visionModule>, configurable: Configurable = {}) {
  const tools = await module.build({ configurable, store: null, sources: new SourceCollector(), effort: "fast" });
  return Object.fromEntries(tools.map((t) => [t.name, t]));
}

describe("imageType", () => {
  it("reads the type from the content", () => {
    expect(imageType(png(1).data)).toBe("image/png");
    expect(imageType(Uint8Array.from([0xff, 0xd8, 0xff, 0xe0]))).toBe("image/jpeg");
    expect(imageType(Buffer.from("GIF87a..."))).toBe("image/gif");
    expect(imageType(Buffer.from("RIFF\0\0\0\0WEBPVP8 "))).toBe("image/webp");
    expect(imageType(Buffer.from("RIFF\0\0\0\0WAVE"))).toBeNull();
    expect(imageType(new Uint8Array())).toBeNull();
  });
});

describe("PageReader", () => {
  it("sends the image as a data URI after the title and page, and strips the reply", async () => {
    const { model, aux: side } = aux("  Page text  ");
    expect(await new PageReader(side).transcribe(" Deed ", png(3))).toBe("Page text");
    const [system, user] = model.calls[0]!;
    expect(system!.content).toBe(TRANSCRIBE_INSTRUCTIONS);
    const parts = user!.content as Record<string, unknown>[];
    expect(parts[0]).toEqual({ type: "text", text: "Title: Deed\n\nPage 3:" });
    expect(parts[1]).toEqual({
      type: "image_url",
      image_url: { url: `data:image/png;base64,${Buffer.from(png(3).data).toString("base64")}`, detail: "auto" },
    });
  });

  it("looks at several pages in one call and raises transport errors", async () => {
    const { model, aux: side } = aux("On page 2.", new Error("down"));
    const reader = new PageReader(side, { maxPages: 2 });
    expect(await reader.look("T", [png(1), png(2)], "Where?")).toBe("On page 2.");
    expect(model.calls[0]![0]!.content).toBe(LOOK_INSTRUCTIONS);
    expect((model.calls[0]![1]!.content as unknown[]).length).toBe(5);
    await expect(reader.look("T", [png(1)], "Where?")).rejects.toThrow("down");
  });

  it("refuses images before calling the model", async () => {
    const { model, aux: side } = aux();
    const reader = new PageReader(side, { maxPages: 0, maxImageBytes: 9 });
    expect(reader.maxPages).toBe(1);
    await expect(reader.describe("T", png(1, "too long"))).rejects.toThrow(VisionError);
    await expect(reader.look("T", [png(1), png(2)], "q")).rejects.toThrow("At most 1 pages");
    await expect(reader.transcribe("T", { page: 2, data: Buffer.from("text") })).rejects.toThrow("Page 2 is not");
    expect(model.calls).toHaveLength(0);
  });
});

describe("SqliteVisualStore", () => {
  it("keeps pages in a file it can share with a PageIndex, across reopening", () => {
    const path = join(dir, "agentruntime.db");
    const index = new PageIndex(path);
    const store = new SqliteVisualStore(path);
    store.put("d", 1, { text: "Hello", model: "ocr" });
    store.close();
    index.close();
    const again = new SqliteVisualStore(path);
    expect(again.get("d", 1)).toEqual({ text: "Hello", caption: null, model: "ocr" });
    again.close();
  });

  it("drives resumable ingestion through pending", async () => {
    const { aux: side } = aux("one", "two", "three");
    const reader = new PageReader(side);
    const store = new SqliteVisualStore(":memory:");
    const docs = [{ doc: "d", pages: 3 }];
    store.put("d", 2, { text: "done before", model: "ocr" });
    for (const ref of store.pending(docs, "text")) {
      store.put(ref.doc, ref.page, { text: await reader.transcribe("D", png(ref.page)), model: "aux" });
    }
    expect(store.pending(docs, "text")).toEqual([]);
    expect(store.pending(docs, "caption")).toHaveLength(3);
    expect(store.get("d", 3)?.text).toBe("two");
    store.close();
  });
});

describe("visionModule", () => {
  it("awaits the host, lists at most VISUALS_LIMIT captions and uses the host's label", async () => {
    const store = new SqliteVisualStore(":memory:");
    for (let page = 1; page <= VISUALS_LIMIT + 2; page++) store.put("7", page, { caption: `c${page}`, model: "m" });
    const { aux: side } = aux("Seen.");
    const module = visionModule({
      reader: new PageReader(side),
      store,
      document: async () => ({ title: "Big", pages: 100 }),
      images: async (_c, _doc, pages) => pages.map((p) => png(p)),
      format: new CitationFormat("Exhibit"),
    });
    expect(module.policy.repeatFree.has(READ_PAGE_IMAGES)).toBe(true);
    expect(module.policy.concurrent.has(READ_PAGE_VISUALS)).toBe(true);
    const tools = await build(module);
    const listed = String(await tools[READ_PAGE_VISUALS]!.invoke({ document: "7" }));
    expect(listed.split("\n")).toHaveLength(VISUALS_LIMIT + 2);
    expect(listed).toContain("[Exhibit 7, Page 1]: c1");
    expect(listed.endsWith("(2 more pages are described; ask for specific pages)")).toBe(true);
    expect(await tools[READ_PAGE_IMAGES]!.invoke({ document: "7", pages: [9], question: "q" })).toBe(
      'Pages [Exhibit 7, Page 9] of "Big":\n\nSeen.',
    );
    store.close();
  });

  it("fails the call when loading the images fails", async () => {
    const store = new SqliteVisualStore(":memory:");
    const { aux: side } = aux();
    const module = visionModule({
      reader: new PageReader(side),
      store,
      document: () => ({ title: "T", pages: 1 }),
      images: () => {
        throw new Error("storage down");
      },
    });
    const tools = await build(module);
    await expect(tools[READ_PAGE_IMAGES]!.invoke({ document: "1", pages: [1], question: "q" })).rejects.toThrow(
      "storage down",
    );
    store.close();
  });
});
