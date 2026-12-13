// The built-in prompt enhancer (SPEC §3.1).

import { type AuxModel, complete } from "./aux-model.js";
import type { Configurable } from "./context.js";
import { scope, withScope } from "./engine-context.js";
import type { Enhancement, PromptEnhancer, YesNo } from "./host.js";
import { log } from "./log.js";
import { pyStrip } from "./py.js";

export const ENHANCER_INSTRUCTIONS =
  "You refine a user's message before an AI assistant reads " +
  "it. Your job is to catch messages that are truly ambiguous, " +
  "malformed, or missing key referents, NOT to rewrite every prompt " +
  "into a longer version.\n" +
  "\n" +
  "Set needs_enhancement=true ONLY when the rewrite would meaningfully " +
  "help the assistant (e.g., resolves a reference like 'the doc', 'she' " +
  "or 'the second one' to what the recent messages name, names a " +
  "missing document, disambiguates a vague verb like 'check' or " +
  "'fix'). If the prompt is already specific, or if the user is " +
  "replying conversationally, set needs_enhancement=false and return " +
  "empty strings for enhanced_prompt and rationale.\n" +
  "\n" +
  "The rewrite must ask for exactly what the user asked for: the same " +
  "action, on the same thing, with the same relationship between the " +
  "things named. 'Add a reminder for the board pack' asks for a " +
  "reminder about the board pack; 'add the reminder to the board " +
  "pack' asks for something else. If the message can be read more " +
  "than one way and the recent messages do not settle which, set " +
  "needs_enhancement=false: the assistant will ask.\n" +
  "\n" +
  "Adding context the assistant already has, saying the answer should " +
  "rely on the user's documents, or telling the assistant to ask the " +
  "user something is paraphrase, not clarification: set " +
  "needs_enhancement=false.\n" +
  "\n" +
  "Write the rewrite as the user's own request, never as a question " +
  "back to the user. Do NOT expand scope, add speculative sub-tasks, " +
  "or answer the question. Preserve the user's language and tone. " +
  "Never invent document names, dates, or facts that are not in the " +
  "user's message or the recent messages.";

export const ENHANCER_FORMAT = `Reply with a JSON object only, with these keys:
- "needs_enhancement": true only if the enhanced version is materially clearer or resolves real ambiguity; false for prompts that are already well-formed, for short conversational replies ("yes", "continue"), and when any rewrite would be paraphrase without added clarity.
- "enhanced_prompt": the refined prompt, empty when needs_enhancement is false. A drop-in replacement written in the same voice and language as the original; do not add tasks the user did not ask for, and keep the user's action and what it applies to unchanged.
- "rationale": one short sentence naming what was clarified, shown to the user under the proposal; empty when needs_enhancement is false.`;

export function enhancerPrompt(message: string, recent: readonly string[], context = ""): string {
  const lines: string[] = context ? [context] : [];
  if (recent.length) lines.push("<recent_messages>", ...recent, "</recent_messages>");
  lines.push("<user_message>", message, "</user_message>");
  return lines.join("\n");
}

export function parseProposal(reply: string): Enhancement | null {
  const start = reply.indexOf("{");
  const end = reply.lastIndexOf("}");
  if (start < 0 || end < start) return null;
  let data: unknown;
  try {
    data = JSON.parse(reply.slice(start, end + 1));
  } catch {
    return null;
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) return null;
  const d = data as Record<string, unknown>;
  if (d.needs_enhancement !== true || typeof d.enhanced_prompt !== "string" || !pyStrip(d.enhanced_prompt)) return null;
  return {
    needsEnhancement: true,
    enhancedPrompt: d.enhanced_prompt,
    rationale: typeof d.rationale === "string" ? d.rationale : "",
  };
}

export interface ModelEnhancerFields {
  model: AuxModel;
  instructions?: string;
  context?: ((configurable: Configurable) => string) | null;
  gate?: YesNo | null;
  rewriteAt?: number;
  timeoutSeconds?: number;
}

/** A `PromptEnhancer` that asks `model` for a rewrite; `gate` lets the host's classifier skip it. */
export class ModelEnhancer implements PromptEnhancer {
  readonly model: AuxModel;
  readonly instructions: string;
  readonly context: ((configurable: Configurable) => string) | null;
  readonly gate: YesNo | null;
  readonly rewriteAt: number;
  readonly timeoutSeconds: number;

  constructor(fields: ModelEnhancerFields) {
    this.model = fields.model;
    this.instructions = fields.instructions ?? ENHANCER_INSTRUCTIONS;
    this.context = fields.context ?? null;
    this.gate = fields.gate ?? null;
    this.rewriteAt = fields.rewriteAt ?? 0.5;
    this.timeoutSeconds = fields.timeoutSeconds ?? 8;
    Object.freeze(this);
  }

  async propose(original: string, recent: string[], configurable: Configurable): Promise<Enhancement | null> {
    try {
      const context = this.context ? this.context(configurable) : "";
      const user = enhancerPrompt(original, recent, context || "");
      const system = `${this.instructions}\n\n${ENHANCER_FORMAT}`;
      const timeout = AbortSignal.timeout(this.timeoutSeconds * 1000);
      const parent = scope().signal;
      const signal = parent ? AbortSignal.any([parent, timeout]) : timeout;
      const reply = await withScope({ signal }, () => complete(this.model, system, user, { task: "prompt_enhancer" }));
      return parseProposal(reply);
    } catch (error) {
      log.warn(`enhancer: no proposal: ${String(error)}`);
      return null;
    }
  }
}
