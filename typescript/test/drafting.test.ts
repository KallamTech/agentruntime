import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { SourceCollector } from "../src/citations.js";
import type { Configurable } from "../src/context.js";
import {
  applyEdit,
  DRAFTING_GUIDANCE,
  draftingModule,
  DraftError,
  type DraftInfo,
  SqliteDraftStore,
  EDIT_DRAFT,
  formatDraft,
  isoTime,
  LIST_DRAFTS,
  MAX_DRAFT_CHARS,
  READ_DRAFT,
  WRITE_DRAFT,
} from "../src/drafting.js";
import type { EngineTool } from "../src/host.js";
import * as agentruntime from "../src/index.js";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "agentruntime-drafting-"));
});
afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

function clock() {
  let t = Date.UTC(2026, 0, 1);
  return () => new Date((t += 1000));
}

async function tools(module: ReturnType<typeof draftingModule>, configurable: Configurable = {}) {
  const built = await module.build({ configurable, store: null, sources: new SourceCollector(), effort: "fast" });
  return Object.fromEntries(built.map((t) => [t.name, t])) as Record<string, EngineTool>;
}

describe("applyEdit", () => {
  it("keeps the draft within MAX_DRAFT_CHARS, counted in code points", () => {
    const base = "x".repeat(MAX_DRAFT_CHARS - 10);
    expect(applyEdit(base, { operation: "append", content: "y".repeat(8) })).toHaveLength(MAX_DRAFT_CHARS);
    expect(() => applyEdit(base, { operation: "append", content: "y".repeat(9) })).toThrow(
      `A draft is limited to ${MAX_DRAFT_CHARS} characters; this one would have ${MAX_DRAFT_CHARS + 1}.`,
    );
    expect(
      applyEdit("😀".repeat(3), { operation: "replace_selection", content: "a", selection: { start: 1, end: 2 } }),
    ).toBe("😀a😀");
  });

  it("rejects selections that aren't whole numbers", () => {
    expect(() =>
      applyEdit("One.", { operation: "replace_selection", content: "x", selection: { start: 0.5, end: 2 } }),
    ).toThrow(DraftError);
  });
});

describe("SqliteDraftStore", () => {
  it("persists drafts, versions and proposals in its file", () => {
    const path = join(dir, "drafts.db");
    const store = new SqliteDraftStore(path, { clock: clock() });
    const made = store.create("Memo", "# Memo", "agent");
    store.apply(made.draft, { operation: "append", content: "Body." }, "agent");
    store.propose(made.draft, { operation: "replace", content: "New." }, "agent");
    store.close();
    const again = new SqliteDraftStore(path);
    expect(again.get(made.draft)?.content).toBe("# Memo\n\nBody.");
    expect(again.versions(made.draft).map((v) => v.version)).toEqual([1, 2]);
    expect(again.pending(made.draft)).toHaveLength(1);
    again.close();
  });

  it("stamps versions with the clock in UTC with milliseconds", () => {
    const store = new SqliteDraftStore(":memory:", { clock: () => new Date(Date.UTC(2026, 4, 2, 3, 4, 5, 67)) });
    expect(store.create("Memo", "x", "agent").at).toBe("2026-05-02T03:04:05.067Z");
    expect(isoTime(new Date(0))).toBe("1970-01-01T00:00:00.000Z");
    store.close();
  });

  it("never reuses the id of a removed draft", () => {
    const store = new SqliteDraftStore(":memory:");
    const first = store.create("One", "x", "agent");
    store.remove(first.draft);
    expect(store.create("Two", "x", "agent").draft).not.toBe(first.draft);
    store.close();
  });

  it("cuts descriptions to MAX_DESCRIPTION_CHARS and leaves a failed accept pending", () => {
    const store = new SqliteDraftStore(":memory:", { clock: clock() });
    const made = store.create("Memo", "Alpha beta.", "agent", `${"d".repeat(400)}`);
    expect(made.description).toHaveLength(agentruntime.MAX_DESCRIPTION_CHARS);
    const p = store.propose(
      made.draft,
      { operation: "replace_selection", content: "Gamma", selection: { start: 0, end: 5 } },
      "agent",
    );
    store.apply(made.draft, { operation: "replace", content: "Other text." }, "user");
    expect(() => store.decide(p.id, true, "user")).toThrow(/changed since proposal/);
    expect(store.pending(made.draft)).toHaveLength(1);
    expect(store.decide(p.id, false, "user")).toBeNull();
    expect(() => store.decide(p.id, true, " ")).toThrow("An edit needs someone who made it.");
    store.close();
  });
});

describe("draftingModule", () => {
  it("lets a run see a draft it created even when the host lists none", async () => {
    const store = new SqliteDraftStore(":memory:");
    const seen: DraftInfo[] = [];
    const module = draftingModule(store, { drafts: () => [], onCreate: async (_c, info) => void seen.push(info) });
    const t = await tools(module);
    expect(await t[WRITE_DRAFT]!.invoke({ title: "Memo", content: "# Memo" })).toBe(
      "Draft 1 created: Memo (version 1).",
    );
    expect(seen.map((i) => i.id)).toEqual(["1"]);
    expect(await t[LIST_DRAFTS]!.invoke({})).toBe("1: Memo (version 1)");
    expect(await t[EDIT_DRAFT]!.invoke({ draft: "1", operation: "append", content: "More." })).toBe(
      "Draft 1 updated to version 2 (added at the end).",
    );
    expect(await (await tools(module))[READ_DRAFT]!.invoke({ draft: "1" })).toBe("No draft 1.");
    store.close();
  });

  it("lists at most 50 drafts and says how many more there are", async () => {
    const store = new SqliteDraftStore(":memory:");
    for (let i = 1; i <= 52; i++) store.create(`Draft ${i}`, "x", "agent");
    const lines = String(await (await tools(draftingModule(store)))[LIST_DRAFTS]!.invoke({})).split("\n");
    expect(lines).toHaveLength(51);
    expect(lines[0]).toBe("52: Draft 52 (version 1)");
    expect(lines[50]).toBe("(2 more not listed)");
    store.close();
  });

  it("reads concurrently, writes in steps, and repeats reads", () => {
    const module = draftingModule(new SqliteDraftStore(":memory:"));
    expect([...module.policy.concurrent].sort()).toEqual([LIST_DRAFTS, READ_DRAFT]);
    expect(module.policy.repeatFree.size).toBe(0);
  });

  it("formats a draft with its title and versions, and exports the guidance", () => {
    const text = formatDraft({ draft: "3", version: 1, title: "T", content: "C", description: "", by: "a", at: "" }, 2);
    expect(text).toBe("Draft 3: T (version 1 of 2)\n\nC");
    expect(DRAFTING_GUIDANCE).toContain("never contains the draft's body");
    expect(agentruntime.DRAFTING_GUIDANCE).toBe(DRAFTING_GUIDANCE);
    expect(agentruntime.draftingModule).toBe(draftingModule);
  });
});
