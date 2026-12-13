// Guidance the agent loads by name when its work needs it (SPEC §25).

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { type EngineTool, ToolPolicy, type ToolRequest } from "./host.js";
import { ToolModule } from "./modules.js";
import { pyStrip } from "./py.js";

export const GUIDANCE_MODULE = "guidance";
export const GUIDANCE_TOOL = "load_guidance";

export const GUIDANCE_DESCRIPTION =
  "Load a guide: detailed instructions for one kind of work, kept out of your instructions " +
  "until the work needs them. When the work in front of you matches a guide's description, " +
  "load it before you start that work. A loaded guide stays in this conversation: don't " +
  "load it again while you can still see it.";

export class Guide {
  constructor(
    readonly description: string,
    readonly text: string | (() => string),
  ) {}

  read(): string {
    return typeof this.text === "function" ? this.text() : this.text;
  }
}

export type Guides = Readonly<Record<string, Guide>>;

function names(guides: Guides): string[] {
  return Object.keys(guides).sort();
}

export function describe(guides: Guides): string {
  const lines = names(guides).map((name) => `- ${name}: ${pyStrip(guides[name]!.description)}`);
  return [GUIDANCE_DESCRIPTION, "", "Guides:", ...lines].join("\n");
}

export function load(guides: Guides, name: string): string {
  const wanted = pyStrip(name);
  const guide = Object.hasOwn(guides, wanted) ? guides[wanted] : undefined;
  if (!guide) return `No guide named "${wanted}". The guides are: ${names(guides).join(", ")}.`;
  return guide.read();
}

export function createGuidanceTool(guides: Guides): EngineTool {
  return tool(({ name }: { name: string }) => load(guides, name), {
    name: GUIDANCE_TOOL,
    description: describe(guides),
    schema: z.object({ name: z.string().describe("The guide's name, as listed.") }),
  }) as unknown as EngineTool;
}

/** The `guidance` module: `load_guidance` over `guides`; off without guides. */
export function guidanceModule(
  guides: Guides,
  options: { when?: ((request: ToolRequest) => boolean) | null } = {},
): ToolModule {
  const loader = createGuidanceTool(guides);
  const any = Object.keys(guides).length > 0;
  return new ToolModule({
    name: GUIDANCE_MODULE,
    build: () => (any ? [loader] : []),
    policy: new ToolPolicy({ untracked: [GUIDANCE_TOOL], repeatFree: [GUIDANCE_TOOL] }),
    when: options.when ?? null,
  });
}
