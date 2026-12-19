import { execSync } from "node:child_process";
import { resolve } from "node:path";

import { AIMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { ToolPolicy } from "../../src/host.js";
import { interrupt } from "../../src/runtime.js";
import { makeHost, ScriptedChatModel } from "../../src/testing.js";

export const FIXTURES = resolve(import.meta.dirname, "../fixtures");
export const PYTHON_SCRIPT = resolve(FIXTURES, "python_interop.py");

/**
 * A shell command that runs Python with the reference `agentruntime` (and psycopg) importable,
 * e.g. `uv run --no-sync --project ../python python`; the Python side of the interop tests.
 */
export const PYTHON = process.env.AGENTRUNTIME_PYTHON ?? null;

export function python(...args: string[]): string {
  const quoted = args.map((a) => `'${a.replace(/'/g, "'\\''")}'`).join(" ");
  return execSync(`${PYTHON} ${quoted}`, { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
}

/** The host the Python script builds: an `ask` tool that pauses, and the model's scripted replies. */
export function askHost(replies: AIMessage[]) {
  const ask = tool(
    ({ question }: { question: string }) =>
      `User said: ${String(interrupt({ type: "input_request", prompt: question }))}`,
    { name: "ask", description: "Ask the user.", schema: z.object({ question: z.string().describe("question") }) },
  );
  const model = new ScriptedChatModel({ responses: replies });
  return { model, host: makeHost(model, [ask], { policy: new ToolPolicy({ pausing: ["ask"], untracked: ["ask"] }) }) };
}

export function askReply(): AIMessage {
  return new AIMessage({
    content: "",
    tool_calls: [{ name: "ask", args: { question: "Which lease?" }, id: "q1", type: "tool_call" }],
  });
}
