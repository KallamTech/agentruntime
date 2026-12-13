import {
  AIMessage,
  AIMessageChunk,
  type BaseMessage,
  HumanMessage,
  type InvalidToolCall,
  type MessageContent,
  SystemMessage,
  type ToolCall,
  ToolMessage,
  type UsageMetadata,
} from "@langchain/core/messages";

/** The thread document format this engine reads and writes (SPEC §6.3). */
export const FORMAT = 1;

export type Role = "system" | "user" | "assistant" | "tool";

/** A message as the thread document stores it. */
export interface MessageJson {
  role: Role;
  content: MessageContent;
  id?: string;
  name?: string;
  meta?: Record<string, unknown>;
  tool_calls?: { id: string; name: string; args: Record<string, unknown> }[];
  invalid_tool_calls?: { id: unknown; name: unknown; args: unknown; error: unknown }[];
  usage?: Record<string, unknown>;
  model?: string;
  finish_reason?: string;
  tool_call_id?: string;
  status?: "error";
}

export class UnknownMessage extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UnknownMessage";
  }
}

const PROVIDER_COPIES = new Set(["tool_calls", "function_call"]);

function kind(message: BaseMessage): string {
  return message.getType();
}

export function isHuman(message: BaseMessage | undefined | null): message is HumanMessage {
  return !!message && kind(message) === "human";
}

export function isAI(message: BaseMessage | undefined | null): message is AIMessage {
  return !!message && kind(message) === "ai";
}

export function isTool(message: BaseMessage | undefined | null): message is ToolMessage {
  return !!message && kind(message) === "tool";
}

export function isSystem(message: BaseMessage | undefined | null): message is SystemMessage {
  return !!message && kind(message) === "system";
}

export function isRemove(message: BaseMessage): boolean {
  return kind(message) === "remove";
}

/** The calls on an assistant message the model can see answered (parsed ones). */
export function toolCalls(message: BaseMessage | undefined | null): ToolCall[] {
  return isAI(message) ? (message.tool_calls ?? []) : [];
}

export function invalidToolCalls(message: BaseMessage | undefined | null): InvalidToolCall[] {
  return isAI(message) ? (message.invalid_tool_calls ?? []) : [];
}

function roleOf(message: BaseMessage): Role {
  switch (kind(message)) {
    case "system":
      return "system";
    case "human":
      return "user";
    case "ai":
      return "assistant";
    case "tool":
      return "tool";
    default:
      throw new UnknownMessage(`cannot store a ${message.constructor.name}`);
  }
}

/** A message as plain JSON (SPEC §6.3), the same document the Python engine writes. */
export function toJson(message: BaseMessage): MessageJson {
  const role = roleOf(message);
  const out: MessageJson = { role, content: message.content };
  if (message.id) out.id = message.id;
  if (message.name) out.name = message.name;
  const meta: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(message.additional_kwargs ?? {})) {
    if (!PROVIDER_COPIES.has(key) && value !== null && value !== undefined) meta[key] = value;
  }
  if (Object.keys(meta).length) out.meta = meta;
  if (isAI(message)) {
    const calls = message.tool_calls ?? [];
    if (calls.length) {
      out.tool_calls = calls.map((c) => ({ id: c.id!, name: c.name, args: c.args }));
    }
    const invalid = message.invalid_tool_calls ?? [];
    if (invalid.length) {
      out.invalid_tool_calls = invalid.map((c) => ({
        id: c.id ?? null,
        name: c.name ?? null,
        args: c.args ?? null,
        error: c.error ?? null,
      }));
    }
    if (message.usage_metadata && Object.keys(message.usage_metadata).length) {
      out.usage = { ...message.usage_metadata };
    }
    const response = (message.response_metadata ?? {}) as Record<string, unknown>;
    const model = response.model_name || response.model;
    if (model) out.model = String(model);
    if (response.finish_reason) out.finish_reason = String(response.finish_reason);
  }
  if (isTool(message)) {
    out.tool_call_id = message.tool_call_id;
    if (message.status === "error") out.status = "error";
  }
  return out;
}

function check(condition: boolean, what: string): void {
  if (!condition) throw new UnknownMessage(what);
}

function isToolCall(call: unknown): call is { id: string; name: string; args: Record<string, unknown> } {
  if (!call || typeof call !== "object") return false;
  const c = call as Record<string, unknown>;
  return typeof c.id === "string" && typeof c.name === "string" && !!c.args && typeof c.args === "object";
}

/** A message from its thread-document JSON. */
export function fromJson(data: MessageJson | Record<string, unknown>): BaseMessage {
  check(
    !!data && typeof data === "object" && !Array.isArray(data),
    `a stored message is an object, not ${typeof data}`,
  );
  const d = data as Record<string, unknown>;
  const role = d.role;
  const content = d.content ?? "";
  check(
    typeof content === "string" || Array.isArray(content),
    `message content is text or parts, not ${JSON.stringify(content).slice(0, 80)}`,
  );
  const fields = {
    content: content as MessageContent,
    additional_kwargs: { ...((d.meta as Record<string, unknown> | undefined) ?? {}) },
    ...(d.id ? { id: String(d.id) } : {}),
    ...(d.name ? { name: String(d.name) } : {}),
  };
  switch (role) {
    case "system":
      return new SystemMessage(fields);
    case "user":
      return new HumanMessage(fields);
    case "assistant": {
      const response: Record<string, unknown> = {};
      if (d.model) response.model_name = d.model;
      if (d.finish_reason) response.finish_reason = d.finish_reason;
      const calls = (d.tool_calls ?? []) as unknown[];
      const invalid = (d.invalid_tool_calls ?? []) as unknown[];
      check(Array.isArray(calls) && calls.every(isToolCall), "a tool call has an id, a name and args");
      check(
        Array.isArray(invalid) && invalid.every((c) => !!c && typeof c === "object"),
        "an invalid tool call is an object",
      );
      return new AIMessage({
        ...fields,
        tool_calls: (calls as { id: string; name: string; args: Record<string, unknown> }[]).map((c) => ({
          id: c.id,
          name: c.name,
          args: c.args,
          type: "tool_call" as const,
        })),
        invalid_tool_calls: (invalid as Record<string, unknown>[]).map(
          (c) => ({ ...c, type: "invalid_tool_call" as const }) as InvalidToolCall,
        ),
        ...(d.usage ? { usage_metadata: d.usage as UsageMetadata } : {}),
        response_metadata: response,
      });
    }
    case "tool":
      check(typeof d.tool_call_id === "string", "a tool result has its tool_call_id");
      return new ToolMessage({
        ...fields,
        tool_call_id: d.tool_call_id as string,
        ...(d.status === "error" ? { status: "error" as const } : {}),
      });
    default:
      throw new UnknownMessage(`unknown message role ${JSON.stringify(role)}`);
  }
}

export interface MessageUpdate {
  content?: MessageContent;
  id?: string | undefined;
  tool_calls?: ToolCall[];
  invalid_tool_calls?: InvalidToolCall[];
  additional_kwargs?: Record<string, unknown>;
}

/** `message.model_copy(update=...)`: a new message of the same kind. */
export function copyMessage(message: BaseMessage, update: MessageUpdate = {}): BaseMessage {
  const base = {
    content: "content" in update ? update.content! : message.content,
    additional_kwargs: update.additional_kwargs ?? { ...(message.additional_kwargs ?? {}) },
    response_metadata: { ...(message.response_metadata ?? {}) },
    ...(message.name ? { name: message.name } : {}),
  };
  const id = "id" in update ? update.id : message.id;
  const withId = id ? { ...base, id } : base;
  switch (kind(message)) {
    case "system":
      return new SystemMessage(withId);
    case "human":
      return new HumanMessage(withId);
    case "ai": {
      const ai = message as AIMessage;
      return new AIMessage({
        ...withId,
        tool_calls: update.tool_calls ?? [...(ai.tool_calls ?? [])],
        invalid_tool_calls: update.invalid_tool_calls ?? [...(ai.invalid_tool_calls ?? [])],
        ...(ai.usage_metadata ? { usage_metadata: ai.usage_metadata } : {}),
      });
    }
    case "tool": {
      const tool = message as ToolMessage;
      return new ToolMessage({
        ...withId,
        tool_call_id: tool.tool_call_id,
        ...(tool.status ? { status: tool.status } : {}),
        ...(tool.artifact !== undefined ? { artifact: tool.artifact } : {}),
      });
    }
    default:
      throw new UnknownMessage(`cannot copy a ${message.constructor.name}`);
  }
}

/** A model reply as a plain AIMessage (a streamed reply arrives as a chunk). */
export function asAIMessage(message: BaseMessage): AIMessage {
  if (message instanceof AIMessage && !(message instanceof AIMessageChunk)) return message;
  if (kind(message) !== "ai") throw new UnknownMessage(`the model returned a ${message.constructor.name}`);
  const chunk = message as AIMessage;
  return new AIMessage({
    content: chunk.content,
    additional_kwargs: { ...(chunk.additional_kwargs ?? {}) },
    response_metadata: { ...(chunk.response_metadata ?? {}) },
    tool_calls: [...(chunk.tool_calls ?? [])],
    invalid_tool_calls: [...(chunk.invalid_tool_calls ?? [])],
    ...(chunk.usage_metadata ? { usage_metadata: chunk.usage_metadata } : {}),
    ...(chunk.id ? { id: chunk.id } : {}),
    ...(chunk.name ? { name: chunk.name } : {}),
  });
}
