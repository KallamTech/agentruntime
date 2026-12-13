// The prompt enhancer: propose a rewrite of the user's prompt, then ask (two steps, so a resume
// re-runs only the asking one).

import { type BaseMessage, HumanMessage } from "@langchain/core/messages";

import type { RunConfig } from "../context.js";
import type { Classifier, PromptEnhancer, YesNo } from "../host.js";
import { log } from "../log.js";
import { isHuman } from "../messages.js";
import { pyStrip } from "../py.js";
import { interrupt } from "../runtime.js";
import { usageTagged } from "../streaming.js";

type State = Record<string, unknown>;

function recentSnippets(messages: BaseMessage[], limit = 4): string[] {
  const out: string[] = [];
  for (const message of messages.slice(0, -1).slice(-limit)) {
    if (typeof message.content !== "string") continue;
    const text = pyStrip(message.content);
    if (!text) continue;
    const role = message.constructor.name.replace("Message", "").toLowerCase() || "msg";
    out.push(`${role}: ${text.slice(0, 400)}`);
  }
  return out;
}

function resolved(original: string, proposal = "", rationale = ""): State {
  return { prompt_enhancement: { proposal, rationale, original, status: "resolved" } };
}

/** The router or the enhancer's gate says the prompt needs no rewrite (SPEC §3.1). */
async function gateSaysNo(
  state: State,
  original: string,
  enhancer: PromptEnhancer,
  classifier: Classifier | null,
): Promise<boolean> {
  const gate = ((state.prompt_enhancement as Record<string, unknown> | undefined) ?? {}).gate;
  if (gate === "no") return true;
  const gated = enhancer as PromptEnhancer & { gate?: YesNo | null; rewriteAt?: number };
  if ((gate !== undefined && gate !== null) || !gated.gate || !classifier) return false;
  let yes: unknown;
  try {
    const answers = await usageTagged("prompt_enhancer", () => classifier.classify(original, { rewrite: gated.gate! }));
    yes = answers.rewrite?.yes;
  } catch (error) {
    log.warn(`prompt_enhancer.propose: gate failed; asking the enhancer: ${String(error)}`);
    return false;
  }
  return typeof yes === "number" && yes < (gated.rewriteAt ?? 0.5);
}

/** Ask the enhancer for a rewrite and keep any proposal on the state. */
export async function promptEnhancerPropose(
  state: State,
  config: RunConfig,
  options: { enhancer: PromptEnhancer | null; classifier?: Classifier | null },
): Promise<State> {
  const configurable = config.configurable ?? {};
  const features = (configurable.features as Record<string, unknown> | undefined) ?? {};
  if (!options.enhancer || !features.prompt_enhancer) return {};
  const messages = (state.messages as BaseMessage[] | undefined) ?? [];
  const last = messages[messages.length - 1];
  if (!isHuman(last) || typeof last.content !== "string") return {};
  const original = last.content;
  if (!pyStrip(original)) return {};
  const existing = (state.prompt_enhancement as Record<string, unknown> | undefined) ?? {};
  if (existing.status === "pending" || existing.status === "resolved") return {};
  if (await gateSaysNo(state, original, options.enhancer, options.classifier ?? null)) return resolved(original);
  const result = await options.enhancer.propose(original, recentSnippets(messages), configurable);
  if (!result || !result.needsEnhancement) return resolved(original);
  const proposal = pyStrip(result.enhancedPrompt || "");
  const rationale = pyStrip(result.rationale || "");
  if (!proposal || proposal === pyStrip(original)) return resolved(original);
  return {
    prompt_enhancement: { proposal, rationale, original, target_id: last.id ?? null, status: "pending" },
  };
}

/** Pause with the proposal and apply the user's answer to the prompt. */
export async function promptEnhancerAsk(state: State): Promise<State> {
  const existing = (state.prompt_enhancement as Record<string, unknown> | undefined) ?? {};
  if (existing.status !== "pending") return {};
  const proposal = (existing.proposal as string) || "";
  const rationale = (existing.rationale as string) || "";
  const original = (existing.original as string) || "";
  const targetId = existing.target_id as string | null | undefined;
  if (!proposal) return resolved(original);
  let banner = `I read your request as:\n\n${proposal}`;
  if (rationale) banner = `${banner}\n\n${rationale}`;
  const response = interrupt({
    type: "input_request",
    title: "Did you mean…?",
    prompt: banner,
    inputRequest: {
      type: "confirm",
      field: "response",
      prompt: "Use this refined version?",
      confirmLabel: "Use refined",
      modifyLabel: "Edit",
      modifyPlaceholder: "Rewrite your request…",
      defaultText: proposal,
    },
  });

  let accepted = false;
  let textReply = "";
  if (response && typeof response === "object" && !Array.isArray(response)) {
    const r = response as Record<string, unknown>;
    accepted = r.accepted === true;
    for (const key of ["response", "notes", "answer"]) {
      const value = r[key];
      if (typeof value === "string" && pyStrip(value)) {
        textReply = pyStrip(value);
        break;
      }
    }
  } else if (typeof response === "string") {
    textReply = pyStrip(response);
  }

  const messages = (state.messages as BaseMessage[] | undefined) ?? [];
  const tail = messages[messages.length - 1];
  const last = isHuman(tail) ? tail : null;
  const newText = accepted ? proposal : textReply || original;
  const done = resolved(original, proposal, rationale);
  if (last !== null && targetId && last.id !== targetId) return done;
  if (last === null || newText === (typeof last.content === "string" ? last.content : "")) return done;
  const rewritten = new HumanMessage({
    content: newText,
    id: last.id!,
    ...(last.name ? { name: last.name } : {}),
    additional_kwargs: { ...(last.additional_kwargs ?? {}) },
    response_metadata: { ...(last.response_metadata ?? {}) },
  });
  return { ...done, messages: [rewritten] };
}
