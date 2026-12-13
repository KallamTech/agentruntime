// The toolmaker: the agent writes a program, tries it, and with its owner's approval keeps it as a
// tool of its own. A made tool runs in the same sandbox as run_code, so it reaches nothing either.

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { Configurable } from "../context.js";
import { scope } from "../engine-context.js";
import { createGuidanceTool, GUIDANCE_TOOL, Guide, type Guides } from "../guidance.js";
import { type EngineTool, ToolPolicy } from "../host.js";
import { ToolModule } from "../modules.js";
import { pyJsonDumps, pyLen, pySlice, pyStr, pyStrip } from "../py.js";
import { forgetToolsets, interrupt } from "../runtime.js";
import { checked, type CodeLimits, DEFAULT_LIMITS, EXITED, formatResult, LANGUAGES, type Sandbox } from "./core.js";

export const TOOLMAKER_MODULE = "toolmaker";
export const MAKE_TOOL = "make_tool";
export const MAKE_CAPABILITY = "make_capability";
/** The one file a made tool's program reads: the call's input, as JSON. */
export const INPUT_FILE = "input.json";

/** A tool the agent made: its program and what it is for. */
export interface MadeTool {
  name: string;
  description: string;
  language: string;
  code: string;
}

/** Where an agent's made tools are kept, by the host: they outlive the run that made them. */
export interface ToolShelf {
  list(configurable: Configurable): MadeTool[] | Promise<MadeTool[]>;
  /** Keeps `made`, in place of one with the same name. */
  save(configurable: Configurable, made: MadeTool): void | Promise<void>;
}

/**
 * A capability the agent made: a kind of work it learned to do, as a guide (when it applies and
 * how to do it) over tools it has, its own made tools among them.
 */
export interface MadeCapability {
  name: string;
  /** When the capability applies. */
  description: string;
  /** How to do the work, step by step. */
  instructions: string;
  /** The tools the instructions use. */
  tools: string[];
}

/** Where an agent's made capabilities are kept, by the host. */
export interface CapabilityShelf {
  list(configurable: Configurable): MadeCapability[] | Promise<MadeCapability[]>;
  /** Keeps `made`, in place of one with the same name. */
  save(configurable: Configurable, made: MadeCapability): void | Promise<void>;
}

export interface ToolmakerOptions {
  /** Offer make_tool and make_capability (default). False: only what is already on the shelves, for an agent given made tools but not the workshop. */
  making?: boolean;
  /** With a shelf: `make_capability`, and `load_guidance` over what was made there. */
  capabilities?: CapabilityShelf | null;
  /** The host's own guides, served by the same `load_guidance` (a host with guides has no other guidance module). */
  guides?: Guides;
  /** The most capabilities one agent may make. */
  maxCapabilities?: number;
  limits?: CodeLimits;
  languages?: readonly string[];
  /** Ask the owner before a new tool is kept (default). The pause shows the program and its trial run. */
  approve?: boolean;
  /** The host's other tools: a made tool may not take their names, and a capability may use them. */
  reserved?: Iterable<string>;
  /** The most tools one agent may make. */
  maxTools?: number;
}

/** What the pause before keeping a tool carries. */
export interface ToolApproval {
  type: "tool_approval";
  prompt: string;
  tool: MadeTool;
  example: string;
  output: string;
}

/** What the pause before keeping a capability carries. */
export interface CapabilityApproval {
  type: "capability_approval";
  prompt: string;
  capability: MadeCapability;
}

const NAME = /^[a-z][a-z0-9_]{2,39}$/;
const MAX_DESCRIPTION = 500;
const MAX_INSTRUCTIONS = 4000;
const MAX_USES = 12;

export const MAKE_TOOL_DESCRIPTION =
  "Make a new tool for yourself from a short program, when a job needs the same computation " +
  "again and again, or the owner asks for a tool. The program gets the call's input as a JSON " +
  `object in the file ${INPUT_FILE} (javascript or typescript: JSON.parse(input.text('${INPUT_FILE}')); ` +
  `python: json.load(open('/input/${INPUT_FILE}'))) and prints its result. It runs in the same ` +
  "sandbox as run_code: no network, no files but its input, nothing kept between calls.\n\n" +
  "Give `example`, a JSON object to try it on: the tool is kept only when that trial ends " +
  "normally, and the owner approves it after seeing the program and what the trial printed. " +
  "Once kept, call it by its name with `input`, a JSON object. Making a tool with the name of " +
  "one you made before replaces it.";

export const MAKE_CAPABILITY_DESCRIPTION =
  "Make a capability: a kind of work you have learned to do, kept so you do it the same good way " +
  "every time. Write `instructions`, the steps that work (which tools to call, in what order, " +
  "what to check), and list in `tools` the tools they use: tools you have now, your own made " +
  "tools included. Make one when the owner asks, or after a job you will clearly be asked to do " +
  "again. The owner approves it before it is kept; from then on it is one of your guides, " +
  `loaded with ${GUIDANCE_TOOL} when a job matches its description. Making one with the name of ` +
  "one you made before replaces it.";

/** A JSON object, given as one or as its text: models write it either way. */
const JSON_OBJECT = z.union([z.string(), z.record(z.string(), z.unknown())]);

function inputOf(given: string | Record<string, unknown>): string {
  let value: unknown = given;
  if (typeof given === "string") {
    try {
      value = JSON.parse(given);
    } catch {
      throw new Error("The input must be a JSON object.");
    }
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("The input must be a JSON object.");
  return pyJsonDumps(value, { ensureAscii: false, separators: [",", ":"] });
}

function run(sandbox: Sandbox, made: MadeTool, input: string, limits: CodeLimits) {
  const files = new Map([[INPUT_FILE, new TextEncoder().encode(input)]]);
  return sandbox.run(made.language, made.code, limits, files, scope().signal);
}

/** Whether the owner's reply keeps the tool: `{accepted: true}` or `true`, nothing else. */
function kept(reply: unknown): [boolean, string] {
  if (reply === true) return [true, ""];
  if (reply && typeof reply === "object") {
    const r = reply as { accepted?: unknown; notes?: unknown };
    return [r.accepted === true, typeof r.notes === "string" ? pyStrip(r.notes) : ""];
  }
  return [false, typeof reply === "string" ? pyStrip(reply) : ""];
}

function madeTool(sandbox: Sandbox, made: MadeTool, limits: CodeLimits): EngineTool {
  return tool(
    async ({ input }: { input: string | Record<string, unknown> }) =>
      formatResult(await run(sandbox, made, inputOf(input), limits), limits),
    {
      name: made.name,
      description: `${made.description}\n\n(A tool you made with ${MAKE_TOOL}. Give its input as a JSON object.)`,
      schema: z.object({ input: JSON_OBJECT.describe("The input, a JSON object") }),
    },
  ) as unknown as EngineTool;
}

/** The guide a made capability is loaded as. */
export function capabilityGuide(made: MadeCapability): Guide {
  const uses = made.tools.length ? `\n\nTools this uses: ${made.tools.join(", ")}.` : "";
  return new Guide(made.description, `${made.instructions}${uses}`);
}

/**
 * The `toolmaker` module: `make_tool`, and every tool the agent has made, kept on `shelf`. A made
 * tool's program sees only its own input, so like run_code without input files it carries no
 * outside content.
 */
export function toolmakerModule(sandbox: Sandbox, shelf: ToolShelf, options: ToolmakerOptions = {}): ToolModule {
  const limits = options.limits ?? DEFAULT_LIMITS;
  const languages = [...(options.languages ?? LANGUAGES)];
  const approve = options.approve ?? true;
  const reserved = new Set([MAKE_TOOL, ...(options.reserved ?? [])]);
  const maxTools = options.maxTools ?? 20;
  const capabilities = options.capabilities ?? null;
  const hostGuides: Guides = options.guides ?? {};
  const maxCapabilities = options.maxCapabilities ?? 20;
  const making = options.making ?? true;
  if (capabilities) {
    reserved.add(MAKE_CAPABILITY);
    reserved.add(GUIDANCE_TOOL);
  }

  const makeCapability = (configurable: Configurable, shelf: CapabilityShelf, known: ReadonlySet<string>) =>
    tool(
      async (args: { name: string; description: string; instructions: string; tools?: string[] | null }) => {
        const name = pyStrip(args.name);
        if (!NAME.test(name)) {
          throw new Error(
            `The name "${pySlice(name, 0, 40)}" is not allowed: use 3 to 40 lowercase letters, digits and "_", starting with a letter.`,
          );
        }
        if (Object.hasOwn(hostGuides, name))
          throw new Error(`There is already a guide called ${name}. Pick another name.`);
        const description = pyStrip(args.description);
        if (!description || pyLen(description) > MAX_DESCRIPTION) {
          throw new Error(`Say when the capability applies in 1 to ${MAX_DESCRIPTION} characters.`);
        }
        const instructions = pyStrip(args.instructions);
        if (!instructions || pyLen(instructions) > MAX_INSTRUCTIONS) {
          throw new Error(`Write the instructions in 1 to ${MAX_INSTRUCTIONS} characters.`);
        }
        const uses = [...new Set((args.tools ?? []).map((t) => pyStrip(String(t))).filter(Boolean))];
        if (uses.length > MAX_USES) throw new Error(`A capability may use at most ${MAX_USES} tools.`);
        const unknown = uses.filter((t) => !known.has(t));
        if (unknown.length)
          throw new Error(`You have no tool called ${unknown.join(", ")}. Make it first, or leave it out.`);
        const shelved = await shelf.list(configurable);
        if (!shelved.some((c) => c.name === name) && shelved.length >= maxCapabilities) {
          throw new Error(`You have made ${shelved.length} capabilities; the limit is ${maxCapabilities}.`);
        }
        const made: MadeCapability = { name, description, instructions, tools: uses };
        if (approve) {
          const approval: CapabilityApproval = {
            type: "capability_approval",
            prompt: `Keep the capability "${name}"?`,
            capability: made,
          };
          const [yes, notes] = kept(interrupt(approval));
          if (!yes) return notes ? `Not kept. The owner said: ${notes}` : "Not kept: the owner declined.";
        }
        await shelf.save(configurable, made);
        forgetToolsets();
        return `Made the capability ${name}. When a job matches it, load it with ${GUIDANCE_TOOL} and follow it.`;
      },
      {
        name: MAKE_CAPABILITY,
        description: MAKE_CAPABILITY_DESCRIPTION,
        schema: z.object({
          name: z.string().describe("snake_case, 3 to 40 characters"),
          description: z.string().describe("When it applies: the kind of job, for choosing it later"),
          instructions: z.string().describe("How to do the work, step by step"),
          tools: z.array(z.string()).nullish().describe("The tools the instructions use, by name"),
        }),
      },
    ) as unknown as EngineTool;

  const make = (configurable: Configurable) =>
    tool(
      async (args: {
        name: string;
        description: string;
        language: string;
        code: string;
        example: string | Record<string, unknown>;
      }) => {
        const name = pyStrip(args.name);
        if (!NAME.test(name)) {
          throw new Error(
            `The name "${pySlice(name, 0, 40)}" is not allowed: use 3 to 40 lowercase letters, digits and "_", starting with a letter.`,
          );
        }
        if (reserved.has(name)) throw new Error(`There is already a tool called ${name}. Pick another name.`);
        const description = pyStrip(args.description);
        if (!description || pyLen(description) > MAX_DESCRIPTION) {
          throw new Error(`Describe what the tool does in 1 to ${MAX_DESCRIPTION} characters.`);
        }
        checked(args.language, args.code, limits, languages);
        const example = inputOf(args.example);
        const shelved = await shelf.list(configurable);
        if (!shelved.some((t) => t.name === name) && shelved.length >= maxTools) {
          throw new Error(`You have made ${shelved.length} tools; the limit is ${maxTools}.`);
        }
        const made: MadeTool = { name, description, language: args.language, code: args.code };
        const trial = await run(sandbox, made, example, limits);
        const output = formatResult(trial, limits);
        if (trial.status !== EXITED || trial.exitCode !== 0) {
          return `The tool was not made: its trial on the example did not end normally.\n${output}`;
        }
        if (approve) {
          const approval: ToolApproval = {
            type: "tool_approval",
            prompt: `Keep the tool "${name}"?`,
            tool: made,
            example,
            output,
          };
          const [yes, notes] = kept(interrupt(approval));
          if (!yes) return notes ? `Not kept. The owner said: ${notes}` : "Not kept: the owner declined.";
        }
        await shelf.save(configurable, made);
        forgetToolsets();
        return `Made the tool ${name}; it is ready to use now. Its trial printed:\n${output}`;
      },
      {
        name: MAKE_TOOL,
        description: MAKE_TOOL_DESCRIPTION,
        schema: z.object({
          name: z.string().describe("snake_case, 3 to 40 characters"),
          description: z.string().describe("What the tool does and what its input holds, for whoever calls it"),
          language: z.string().describe(languages.join(", ")),
          code: z.string(),
          example: JSON_OBJECT.describe("A JSON object to try it on"),
        }),
      },
    ) as unknown as EngineTool;

  return new ToolModule({
    name: TOOLMAKER_MODULE,
    build: async (request) => {
      const shelved = await shelf.list(request.configurable);
      const usable = shelved.filter(
        (t) => NAME.test(t.name) && !reserved.has(t.name) && languages.includes(t.language),
      );
      const tools = [
        ...(making ? [make(request.configurable)] : []),
        ...usable.map((made) => madeTool(sandbox, made, limits)),
      ];
      if (!capabilities) return tools;
      const known = new Set([...(options.reserved ?? []), ...usable.map((t) => t.name)]);
      const guides: Record<string, Guide> = { ...hostGuides };
      for (const made of await capabilities.list(request.configurable)) {
        if (NAME.test(made.name) && !Object.hasOwn(hostGuides, made.name)) guides[made.name] = capabilityGuide(made);
      }
      if (making) tools.push(makeCapability(request.configurable, capabilities, known));
      if (Object.keys(guides).length) tools.push(createGuidanceTool(guides));
      return tools;
    },
    policy: new ToolPolicy({
      pausing: approve ? [MAKE_TOOL, MAKE_CAPABILITY] : [],
      untracked: [GUIDANCE_TOOL],
      repeatFree: [GUIDANCE_TOOL],
    }),
    labels: {
      [MAKE_TOOL]: (args) => `Making a tool: ${pyStr((args as { name?: unknown }).name ?? "")}`,
      [MAKE_CAPABILITY]: (args) => `Making a capability: ${pyStr((args as { name?: unknown }).name ?? "")}`,
      [GUIDANCE_TOOL]: (args) => `Following ${pyStr((args as { name?: unknown }).name ?? "a guide")}`,
    },
  });
}
