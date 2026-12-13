// What the agent gets: `ask_peer` and `cancel_peer_request`, `post`, and the board.

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { type Configurable, ENGINE_KEYS } from "../context.js";
import { type EngineTool, type PromptProvider, ToolPolicy, type ToolRequest } from "../host.js";
import { ToolModule } from "../modules.js";
import { oneLine } from "./identity.js";
import { ASK_TOOL, type PeerNode, VIA_CONTEXT, VIA_METADATA, viaOf } from "./node.js";

export const CANCEL_TOOL = "cancel_peer_request";
export const POST_TOOL = "post";
export const READ_TOOL = "read_board";
const KEPT_ENGINE_KEYS = new Set(["user_id", "session_id"]);

/** The run keys a reply's run needs again: the host's, and the user and session. */
function context(configurable: Configurable): Record<string, unknown> {
  const kept: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(configurable)) {
    if (ENGINE_KEYS.has(key) && !KEPT_ENGINE_KEYS.has(key)) continue;
    try {
      if (JSON.stringify(value) === undefined) continue;
    } catch {
      continue;
    }
    kept[key] = value;
  }
  return kept;
}

/** `ask_peer` sends data off the device, so the module is `external`: the guard treats it as outbound. */
export function peersModule(node: PeerNode): ToolModule {
  const build = (request: ToolRequest): EngineTool[] => {
    const configurable = request.configurable;
    const names = Object.values(node.peers)
      .map((p) => p.name)
      .sort();
    const askPeer = tool(
      async ({ peer, request: text }: { peer: string; request: string }) => {
        const requestId = await node.ask(peer, text, {
          threadId: String(configurable.thread_id),
          context: context(configurable),
          via: viaOf({ [VIA_METADATA]: configurable[VIA_CONTEXT] }),
        });
        const name = node.peers[node.resolve(peer)]!.name;
        return (
          `Sent to ${name} as request ${requestId}. Their agent's reply will arrive as a ` +
          "message; carry on meanwhile and tell the user it was sent."
        );
      },
      {
        name: ASK_TOOL,
        description:
          "Ask a colleague's agent anything, on their device: a question, something it did " +
          "or knows, or a task; it answers with what it has. Write the request so it stands on its own; it leaves " +
          `this device. The reply arrives later as a message. Colleagues: ${names.join(", ") || "none paired"}.`,
        schema: z.object({ peer: z.string(), request: z.string() }),
      },
    ) as unknown as EngineTool;
    const cancel = tool(
      async ({ request: id }: { request: string }) =>
        (await node.cancel(id)) ? `Cancelled request ${id}.` : `No open request ${id}.`,
      {
        name: CANCEL_TOOL,
        description: "Cancel a request sent with ask_peer that is no longer needed.",
        schema: z.object({ request: z.string() }),
      },
    ) as unknown as EngineTool;
    return [askPeer, cancel];
  };
  return new ToolModule({
    name: "peers",
    build,
    external: true,
    policy: new ToolPolicy({ untracked: [CANCEL_TOOL] }),
  });
}

/** `read_board` and `post`. External: reading brings in other members' text, so the turn
 * counts as having read outside content, and posting shares data off the device. */
export function boardModule(node: PeerNode, room: string): ToolModule {
  const build = (): EngineTool[] => {
    const name = oneLine(node.boards[room]!.doc.name, 80);
    const readBoard = tool(
      async () => {
        const board = node.boards[room];
        return (board ? board.render(node.id) : "") || "The board is empty.";
      },
      {
        name: READ_TOOL,
        description: `Read the shared board of the room ${name}: what its members posted.`,
        schema: z.object({}),
      },
    ) as unknown as EngineTool;
    const post = tool(async ({ key, text }: { key: string; text: string }) => node.post(room, key, text), {
      name: POST_TOOL,
      description:
        `Share an entry on the board of the room ${name}, which its members and their ` +
        "agents see: a finding, a decision, where something is. Writing a key again " +
        "replaces your entry; an empty text removes it. Only you write your entries.",
      schema: z.object({ key: z.string(), text: z.string() }),
    }) as unknown as EngineTool;
    return [readBoard, post];
  };
  return new ToolModule({
    name: "board",
    build,
    external: true,
    policy: new ToolPolicy({ untracked: [POST_TOOL, READ_TOOL] }),
  });
}

/** `prompts` with a line about the room's board after the memory context. Only the room
 * name (signed by its creator) and a count reach the prompt; the entries come through `read_board`. */
export class BoardPrompts implements PromptProvider {
  constructor(
    private readonly prompts: PromptProvider,
    private readonly node: PeerNode,
    private readonly room: string,
  ) {}

  systemPrompt(configurable: Configurable, effort: string): string {
    return this.prompts.systemPrompt(configurable, effort);
  }

  attachmentManifest(configurable: Configurable): string {
    return this.prompts.attachmentManifest(configurable);
  }

  async memoryContext(
    configurable: Configurable,
    store: unknown,
    options: { subgraphResearch: unknown[] | null | undefined; retrievedIndex: string[] },
  ): Promise<string> {
    const memory = await this.prompts.memoryContext(configurable, store, options);
    const board = this.node.boards[this.room];
    const shown = board ? board.summary(this.node.id) : "";
    return [memory, shown].filter(Boolean).join("\n\n");
  }

  planBlock(plan: Record<string, unknown>[]): string {
    return this.prompts.planBlock(plan);
  }

  loopWarning(toolCalls: Record<string, unknown>[]): string | null | undefined {
    return this.prompts.loopWarning?.(toolCalls);
  }
}
