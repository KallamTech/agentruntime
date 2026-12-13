// Turn routing and fast-mode escalation (SPEC §18).

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { Configurable } from "./context.js";
import {
  type Answers,
  Choice,
  type Classifier,
  type EngineTool,
  type Route,
  ToolPolicy,
  type TurnRouter,
  type YesNo,
} from "./host.js";
import { log } from "./log.js";
import { ToolModule } from "./modules.js";
import { pySlice, pyStrip } from "./py.js";
import { emitEvent } from "./streaming.js";

export const ROUTE_MAX_CHARS = 4000;
export const EFFORT_INSTRUCTIONS = "Which assistant mode does this request need?";
export const DEFAULT_EFFORT_CRITERIA: Readonly<Record<string, string>> = Object.freeze({
  fast:
    "A question or lookup answered directly: facts from the documents, a " +
    "summary of one document, lists, dates, short explanations, greetings; " +
    "or one simple change the user states outright.",
  thinking:
    "Work that needs planning or several steps: drafting a document, comparing " +
    "or synthesizing several sources with citations, verifying citations, deep " +
    "research, or many changes at once.",
});

export const ESCALATION_TOOL = "request_thinking_mode";
export const ESCALATION_MODULE = "escalation";

export interface ClassifierRouterFields {
  classifier: Classifier;
  criteria?: Readonly<Record<string, string>>;
  threshold?: number;
  upgradeOnly?: boolean;
  rewrite?: YesNo | null;
  rewriteAt?: number;
  rewriteWhen?: (configurable: Configurable) => boolean;
}

/** A router that asks `classifier` the turn's effort, and whether a rewrite may help. */
export class ClassifierRouter implements TurnRouter {
  readonly classifier: Classifier;
  readonly criteria: Readonly<Record<string, string>>;
  readonly threshold: number;
  readonly upgradeOnly: boolean;
  readonly rewrite: YesNo | null;
  readonly rewriteAt: number;
  readonly rewriteWhen: (configurable: Configurable) => boolean;

  constructor(fields: ClassifierRouterFields) {
    this.classifier = fields.classifier;
    this.criteria = fields.criteria ?? DEFAULT_EFFORT_CRITERIA;
    this.threshold = fields.threshold ?? 0.5;
    this.upgradeOnly = fields.upgradeOnly ?? true;
    this.rewrite = fields.rewrite ?? null;
    this.rewriteAt = fields.rewriteAt ?? 0.5;
    this.rewriteWhen = fields.rewriteWhen ?? (() => true);
    Object.freeze(this);
  }

  async route(text: string, requested: string, configurable: Configurable): Promise<Route | null> {
    const questions: Record<string, Choice | YesNo> = {};
    if (!(this.upgradeOnly && requested === "thinking")) {
      questions.effort = new Choice(EFFORT_INSTRUCTIONS, this.criteria);
    }
    const askRewrite = this.rewrite !== null && this.rewriteWhen(configurable);
    if (askRewrite) questions.rewrite = this.rewrite!;
    if (!Object.keys(questions).length || !pyStrip(text)) return null;
    const answers = await this.classifier.classify(pySlice(text, 0, ROUTE_MAX_CHARS), questions);
    return {
      effort: this.effort(answers.effort, requested),
      rewrite: askRewrite ? this.rewriteHint(answers.rewrite) : null,
    };
  }

  private effort(answer: Answers[string] | undefined, requested: string): string {
    if (!answer || (answer.confidence ?? 0) < this.threshold) return requested;
    if (this.upgradeOnly) return answer.choice === "thinking" ? "thinking" : requested;
    return typeof answer.choice === "string" ? answer.choice : requested;
  }

  private rewriteHint(answer: Answers[string] | undefined): "no" | "maybe" {
    const yes = answer?.yes;
    return typeof yes === "number" && yes < this.rewriteAt ? "no" : "maybe";
  }
}

const NOT_SAVED =
  "The escalation marker could not be saved; respond to the user with a plain prose " +
  "message suggesting they switch to thinking mode and retry.";

/** `request_thinking_mode(reason)`, offered in fast effort only; `criteria` is its description. */
export function escalationModule(
  criteria: string,
  save: ((configurable: Configurable, reason: string) => Promise<void>) | null = null,
): ToolModule {
  return new ToolModule({
    name: ESCALATION_MODULE,
    build: (request) => [
      tool(
        async ({ reason }: { reason: string }) => {
          const text = pyStrip(reason || "");
          if (save) {
            try {
              await save(request.configurable, text);
            } catch (error) {
              log.error("escalation: saving the reason failed", error);
              return NOT_SAVED;
            }
          }
          emitEvent({ type: "escalation", reason: text });
          return (
            `Escalation marker recorded: ${text}. Now respond with a short prose message ` +
            "asking the user to switch to thinking mode and retry. No more tool calls."
          );
        },
        {
          name: ESCALATION_TOOL,
          description: criteria,
          schema: z.object({
            reason: z
              .string()
              .describe("One concrete sentence naming the specific requirement that exceeds fast mode."),
          }),
        },
      ) as unknown as EngineTool,
    ],
    policy: new ToolPolicy({ untracked: [ESCALATION_TOOL] }),
    when: (request) => request.effort === "fast",
  });
}
