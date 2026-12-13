import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { EngineTool } from "../host.js";
import { pyStrip } from "../py.js";
import { interrupt } from "../runtime.js";

const DESCRIPTION = `Ask the user a clarifying question and pause until they answer.

Use ONLY when you genuinely cannot disambiguate between meaningfully different paths from context, for example when the user referred to "the contract" and there are several, or when a destructive action depends on which document they meant. Do NOT use for stylistic preferences, restatements, or anything you can answer reasonably from context; guessing is cheaper than pausing for those.

Args:
    question: A short, specific question. Include the concrete options when relevant (e.g., "Did you mean the NDA or the MSA?"). One question at a time.

Returns:
    The user's free-text response. Resume your work using it.`;

/** `ask_user`: pause the run with a question; the user's answer is the result. */
export function createAskUserTool(): EngineTool {
  return tool(
    ({ question }: { question: string }, config) => {
      const prompt = pyStrip(question || "") || "Please clarify.";
      const toolCallId = (config as { toolCall?: { id?: string } } | undefined)?.toolCall?.id ?? null;
      const response = interrupt({
        type: "input_request",
        title: "Question for you",
        prompt,
        tool_call_id: toolCallId,
        inputRequest: { type: "text", field: "response", prompt, modifyPlaceholder: "Your answer..." },
      });
      if (response && typeof response === "object" && !Array.isArray(response)) {
        for (const key of ["response", "answer", "notes"]) {
          const value = (response as Record<string, unknown>)[key];
          if (typeof value === "string" && pyStrip(value)) return pyStrip(value);
        }
        return "";
      }
      return typeof response === "string" ? pyStrip(response) : "";
    },
    {
      name: "ask_user",
      description: DESCRIPTION,
      schema: z.object({ question: z.string() }),
    },
  ) as unknown as EngineTool;
}
