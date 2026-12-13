import { describe, expect, it } from "vitest";

import { SourceCollector } from "../src/citations.js";
import { Guide, guidanceModule, load } from "../src/guidance.js";
import type { ToolRequest } from "../src/host.js";

function request(): ToolRequest {
  return { configurable: {}, store: null, sources: new SourceCollector(), effort: "thinking" };
}

describe("guidance", () => {
  it("reads a guide when it is loaded", async () => {
    let reads = 0;
    const guides = {
      drafting: new Guide("How to draft.", () => {
        reads += 1;
        return "The text.";
      }),
    };
    const tools = await guidanceModule(guides).build(request());
    expect(reads).toBe(0);
    expect(load(guides, " drafting ")).toBe("The text.");
    expect(reads).toBe(1);
    expect(tools.map((t) => t.name)).toEqual(["load_guidance"]);
  });

  it("offers no tool without guides", async () => {
    expect(await guidanceModule({}).build(request())).toEqual([]);
  });
});
