// Tool modules: named sets of tools with the policy they need, chosen per run (SPEC §10).

import type { BaseMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { Configurable } from "./context.js";
import { type EngineTool, ToolPolicy, type ToolProvider, type ToolRequest, type ToolSet } from "./host.js";
import { isAI } from "./messages.js";
import { pyStrip } from "./py.js";
import { stepProgress } from "./runtime.js";

export const SELECTION_KEY = "tool_selection";

export const OPEN_TOOLS = "open_tools";
export const OPEN_TOOLS_MODULE = "open_tools";
export const OPEN_MODULES_KEY = "open_modules";

export const OPEN_TOOLS_DESCRIPTION =
  "Open groups of tools. A group's tools are offered only once the group is open. When the " +
  "work needs tools from a group below, open it first, then call them. An opened group " +
  "stays open.";

export const OPENED_ON_CALL =
  "`{tool}` is in the {group} group, which wasn't open. It is open now: call `{tool}` again.";

export const NO_POLICY = new ToolPolicy();
export const OPEN_POLICY = new ToolPolicy({ untracked: [OPEN_TOOLS] });

/** Deferred modules a thread has opened: module name -> its tools (SPEC §27). */
export type OpenModules = Readonly<Record<string, readonly string[]>>;

/** `OPENED_ON_CALL` for `tool` of `group`. */
export function openedOnCall(tool: string, group: string): string {
  return OPENED_ON_CALL.replaceAll("{tool}", tool).replaceAll("{group}", group);
}

export type ToolBuilder = (request: ToolRequest) => EngineTool[] | Promise<EngineTool[]>;
/** `(configurable, store, prompt) -> text` for a task's memory context (SPEC §11). */
export type ModuleContext = (configurable: Configurable, store: unknown, prompt: string) => string | Promise<string>;

export interface ToolModuleFields {
  name: string;
  build: ToolBuilder;
  policy?: ToolPolicy;
  /** Served by a third party; the guard treats its tools as outbound. */
  external?: boolean;
  /** Whether the module applies to this request; absent: always. */
  when?: ((request: ToolRequest) => boolean) | null;
  /** Tools of other modules this one takes over while it is on. */
  takes?: Iterable<string>;
  /** Per tool: `args -> label` for its status line (null or empty: the next label). */
  labels?: Readonly<Record<string, (args: unknown) => string | null | undefined>>;
  /** Offered only once the agent opens it with `open_tools` (SPEC §27). */
  deferred?: boolean;
  /** One line for `open_tools`' list of groups. */
  summary?: string;
  /** What a task with `moduleContext` shows of this module in its memory context (SPEC §11). */
  context?: ModuleContext | null;
}

/** `search_documents` -> `Search documents`: a label function for hosts without one. */
export function humanize(name: string, _args?: unknown): string {
  const words = name.replace(/__/g, " ").replace(/_/g, " ").split(/\s+/).filter(Boolean).join(" ");
  return words ? words.slice(0, 1).toUpperCase() + words.slice(1) : name;
}

export class ToolModule {
  readonly name: string;
  readonly build: ToolBuilder;
  readonly policy: ToolPolicy;
  readonly external: boolean;
  readonly when: ((request: ToolRequest) => boolean) | null;
  readonly takes: ReadonlySet<string>;
  readonly labels: Readonly<Record<string, (args: unknown) => string | null | undefined>>;
  readonly deferred: boolean;
  readonly summary: string;
  readonly context: ModuleContext | null;

  constructor(fields: ToolModuleFields) {
    this.name = fields.name;
    this.build = fields.build;
    this.policy = fields.policy ?? NO_POLICY;
    this.external = fields.external ?? false;
    this.when = fields.when ?? null;
    this.takes = new Set(fields.takes ?? []);
    this.labels = fields.labels ?? {};
    this.deferred = fields.deferred ?? false;
    this.summary = fields.summary ?? "";
    this.context = fields.context ?? null;
  }

  with(fields: Partial<ToolModuleFields>): ToolModule {
    return new ToolModule({ ...this, ...fields });
  }
}

export function describeGroups(modules: readonly ToolModule[]): string {
  const lines = modules.map((m) => `- ${m.name}: ${pyStrip(m.summary)}`);
  return [OPEN_TOOLS_DESCRIPTION, "", "Groups:", ...lines].join("\n");
}

function callsOf(message: BaseMessage): { name: string; args?: Record<string, unknown> }[] {
  return isAI(message) ? (message.tool_calls ?? []) : [];
}

/** The opened modules a compaction keeps open (SPEC §27). */
export function stillOpen(
  openModules: OpenModules,
  kept: readonly BaseMessage[],
  turn: readonly BaseMessage[],
): Record<string, string[]> {
  const called = new Set<string>();
  const named = new Set<string>();
  for (const message of [...kept, ...turn]) for (const call of callsOf(message)) called.add(call.name);
  for (const message of turn) {
    for (const call of callsOf(message)) {
      const groups = call.name === OPEN_TOOLS ? call.args?.["groups"] : undefined;
      if (Array.isArray(groups)) for (const g of groups) if (typeof g === "string") named.add(pyStrip(g));
    }
  }
  const out: Record<string, string[]> = {};
  for (const [name, tools] of Object.entries(openModules)) {
    if (named.has(name) || tools.some((t) => called.has(t))) out[name] = [...tools];
  }
  return out;
}

/** Which modules and tools a run may use; names may be either. */
export class ToolSelection {
  readonly only: ReadonlySet<string> | null;
  readonly without: ReadonlySet<string>;

  constructor(fields: { only?: Iterable<string> | null; without?: Iterable<string> } = {}) {
    this.only = fields.only === null || fields.only === undefined ? null : new Set(fields.only);
    this.without = new Set(fields.without ?? []);
  }

  static of(configurable: Configurable): ToolSelection | null {
    const raw = configurable[SELECTION_KEY];
    if (raw === null || raw === undefined || raw instanceof ToolSelection) return (raw as ToolSelection | null) ?? null;
    const r = raw as { only?: Iterable<string> | null; without?: Iterable<string> | null };
    return new ToolSelection({ only: r.only ?? null, without: r.without ?? [] });
  }

  allows(...names: (string | null | undefined)[]): boolean {
    const named = names.filter((n): n is string => !!n);
    if (named.some((n) => this.without.has(n))) return false;
    return this.only === null || named.some((n) => this.only!.has(n));
  }

  toConfig(): { only: string[] | null; without: string[] } {
    return { only: this.only === null ? null : [...this.only].sort(), without: [...this.without].sort() };
  }
}

/** `tools` narrowed to the run's selection; `modules` maps tool to module name. */
export function selected(
  tools: EngineTool[],
  modules: Record<string, string>,
  configurable: Configurable,
): EngineTool[] {
  const selection = ToolSelection.of(configurable);
  if (selection === null) return [...tools];
  return tools.filter((t) => selection.allows(t.name, modules[t.name]));
}

/** A tool provider assembled from modules. */
export class ModularTools implements ToolProvider {
  readonly modules: ToolModule[];
  policy: ToolPolicy;
  private readonly labelOf: ((name: string, args: unknown) => string) | null;
  private readonly onNewTurn: ((configurable: Configurable) => void) | null;
  private readonly labels: ToolModule["labels"];

  constructor(
    modules: Iterable<ToolModule>,
    options: {
      policy?: ToolPolicy;
      label?: ((name: string, args: unknown) => string) | null;
      newTurn?: ((configurable: Configurable) => void) | null;
    } = {},
  ) {
    this.modules = [...modules];
    const names = this.modules.map((m) => m.name);
    if (new Set(names).size !== names.length) throw new Error(`duplicate module names: ${JSON.stringify(names)}`);
    this.policy = ToolPolicy.merge(
      options.policy ?? NO_POLICY,
      ...this.modules.map((m) => m.policy),
      ...(this.modules.some((m) => m.deferred) ? [OPEN_POLICY] : []),
    );
    this.labelOf = options.label ?? null;
    this.labels = Object.assign({}, ...this.modules.map((m) => m.labels)) as ToolModule["labels"];
    this.onNewTurn = options.newTurn ?? null;
  }

  private active(request: ToolRequest): ToolModule[] {
    const selection = ToolSelection.of(request.configurable);
    return this.modules.filter(
      (module) =>
        (module.when === null || module.when(request)) && !(selection !== null && selection.without.has(module.name)),
    );
  }

  private static deferring(request: ToolRequest): boolean {
    const selection = ToolSelection.of(request.configurable);
    return selection === null || selection.only === null;
  }

  private closed(request: ToolRequest): ToolModule[] {
    if (!ModularTools.deferring(request)) return [];
    const open = request.openModules ?? {};
    return this.active(request).filter((m) => m.deferred && !Object.hasOwn(open, m.name));
  }

  async tools(request: ToolRequest): Promise<ToolSet> {
    const open = request.openModules ?? {};
    const active = this.active(request);
    const deferred = ModularTools.deferring(request) ? active.filter((m) => m.deferred) : [];
    const closed = new Set(deferred.filter((m) => !Object.hasOwn(open, m.name)).map((m) => m.name));
    const on = active.filter((m) => !closed.has(m.name));
    const tools: EngineTool[] = [];
    const external = new Set<string>();
    const modules: Record<string, string> = {};
    const taken = new Map<string, string>();
    for (const module of on) for (const tool of module.takes) taken.set(tool, module.name);
    for (const module of on) {
      for (const tool of await module.build(request)) {
        if ((taken.get(tool.name) ?? module.name) !== module.name) continue;
        if (Object.hasOwn(modules, tool.name)) {
          throw new Error(`tool '${tool.name}' in both '${modules[tool.name]}' and '${module.name}'`);
        }
        modules[tool.name] = module.name;
        tools.push(tool);
        if (module.external) external.add(tool.name);
      }
    }
    if (deferred.length > 0) {
      if (Object.hasOwn(modules, OPEN_TOOLS)) {
        throw new Error(`tool '${OPEN_TOOLS}' in both '${modules[OPEN_TOOLS]}' and the engine`);
      }
      tools.push(this.openTool(deferred, request));
      modules[OPEN_TOOLS] = OPEN_TOOLS_MODULE;
    }
    return { tools, external, modules };
  }

  private async offered(module: ToolModule, request: ToolRequest): Promise<string[]> {
    const selection = ToolSelection.of(request.configurable);
    return (await module.build(request))
      .filter((t) => selection === null || selection.allows(t.name, module.name))
      .map((t) => t.name);
  }

  /** The closed deferred module that offers the tool `name`, and its tools. */
  async deferredModule(name: string, request: ToolRequest): Promise<[string, string[]] | null> {
    for (const module of this.closed(request)) {
      const offered = await this.offered(module, request);
      if (offered.includes(name)) return [module.name, offered];
    }
    return null;
  }

  private openTool(deferred: ToolModule[], request: ToolRequest): EngineTool {
    const byName = new Map(deferred.map((m) => [m.name, m]));
    const listed = [...byName.keys()].join(", ");
    const openTools = async ({ groups }: { groups: string[] }): Promise<string> => {
      const progress = stepProgress();
      const opened: Record<string, readonly string[]> = {
        ...((progress[OPEN_MODULES_KEY] as OpenModules | undefined) ?? request.openModules ?? {}),
      };
      const wanted = [...new Set(groups.map((g) => pyStrip(g)).filter(Boolean))];
      if (wanted.length === 0) return `Name a group to open. The groups are: ${listed}.`;
      const lines: string[] = [];
      let unknown = false;
      for (const name of wanted) {
        const module = byName.get(name);
        if (module === undefined) {
          lines.push(`No group named "${name}".`);
          unknown = true;
        } else if (Object.hasOwn(opened, name)) {
          lines.push(`${name} is already open.`);
        } else {
          const offered = await this.offered(module, request);
          if (offered.length > 0) {
            opened[name] = offered;
            lines.push(`Opened ${name}: ${offered.join(", ")}.`);
          } else {
            lines.push(`${name} has no tools to offer now.`);
          }
        }
      }
      if (unknown) lines.push(`The groups are: ${listed}.`);
      progress[OPEN_MODULES_KEY] = opened;
      return lines.join("\n");
    };
    return tool(openTools, {
      name: OPEN_TOOLS,
      description: describeGroups(deferred),
      schema: z.object({ groups: z.array(z.string()).describe("The groups' names, as listed.") }),
    }) as unknown as EngineTool;
  }

  label(name: string, args: unknown): string {
    const build = Object.hasOwn(this.labels, name) ? this.labels[name] : undefined;
    if (build) {
      let text: string | null | undefined;
      try {
        text = build(args);
      } catch {
        text = null;
      }
      if (text) return text;
    }
    return this.labelOf ? this.labelOf(name, args) : name;
  }

  newTurn(configurable: Configurable): void {
    this.onNewTurn?.(configurable);
  }
}

/** A module of fixed, request-independent tools. */
export function moduleOf(
  name: string,
  tools: EngineTool[],
  policy: ToolPolicy = NO_POLICY,
  options: Omit<ToolModuleFields, "name" | "build" | "policy"> = {},
): ToolModule {
  const fixed = [...tools];
  return new ToolModule({ name, build: () => fixed, policy, ...options });
}
