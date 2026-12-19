"""The built-in prompt enhancer (SPEC §3.1)."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Callable

from agentruntime.aux_model import AuxModel, complete
from agentruntime.host import YesNo

log = logging.getLogger(__name__)

ENHANCER_INSTRUCTIONS = (
    "You refine a user's message before an AI assistant reads "
    "it. Your job is to catch messages that are truly ambiguous, "
    "malformed, or missing key referents, NOT to rewrite every prompt "
    "into a longer version.\n"
    "\n"
    "Set needs_enhancement=true ONLY when the rewrite would meaningfully "
    "help the assistant (e.g., resolves a reference like 'the doc', 'she' "
    "or 'the second one' to what the recent messages name, names a "
    "missing document, disambiguates a vague verb like 'check' or "
    "'fix'). If the prompt is already specific, or if the user is "
    "replying conversationally, set needs_enhancement=false and return "
    "empty strings for enhanced_prompt and rationale.\n"
    "\n"
    "The rewrite must ask for exactly what the user asked for: the same "
    "action, on the same thing, with the same relationship between the "
    "things named. 'Add a reminder for the board pack' asks for a "
    "reminder about the board pack; 'add the reminder to the board "
    "pack' asks for something else. If the message can be read more "
    "than one way and the recent messages do not settle which, set "
    "needs_enhancement=false: the assistant will ask.\n"
    "\n"
    "Adding context the assistant already has, saying the answer should "
    "rely on the user's documents, or telling the assistant to ask the "
    "user something is paraphrase, not clarification: set "
    "needs_enhancement=false.\n"
    "\n"
    "Write the rewrite as the user's own request, never as a question "
    "back to the user. Do NOT expand scope, add speculative sub-tasks, "
    "or answer the question. Preserve the user's language and tone. "
    "Never invent document names, dates, or facts that are not in the "
    "user's message or the recent messages."
)

ENHANCER_FORMAT = """Reply with a JSON object only, with these keys:
- "needs_enhancement": true only if the enhanced version is materially clearer or resolves real ambiguity; false for prompts that are already well-formed, for short conversational replies ("yes", "continue"), and when any rewrite would be paraphrase without added clarity.
- "enhanced_prompt": the refined prompt, empty when needs_enhancement is false. A drop-in replacement written in the same voice and language as the original; do not add tasks the user did not ask for, and keep the user's action and what it applies to unchanged.
- "rationale": one short sentence naming what was clarified, shown to the user under the proposal; empty when needs_enhancement is false."""


@dataclass(frozen=True)
class Proposal:
    needs_enhancement: bool
    enhanced_prompt: str = ""
    rationale: str = ""


def enhancer_prompt(message: str, recent: list[str], context: str = "") -> str:
    lines: list[str] = [context] if context else []
    if recent:
        lines += ["<recent_messages>", *recent, "</recent_messages>"]
    lines += ["<user_message>", message, "</user_message>"]
    return "\n".join(lines)


def parse_proposal(reply: str) -> Proposal | None:
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(reply[start : end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("needs_enhancement") is not True:
        return None
    prompt = data.get("enhanced_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    rationale = data.get("rationale")
    return Proposal(True, prompt, rationale if isinstance(rationale, str) else "")


@dataclass(frozen=True)
class ModelEnhancer:
    """A ``PromptEnhancer`` that asks ``model`` for a rewrite; ``gate`` lets the host's
    classifier skip it for prompts that don't need one (SPEC §3.1)."""

    model: AuxModel
    instructions: str = ENHANCER_INSTRUCTIONS
    context: Callable[[dict], str] | None = None
    gate: YesNo | None = None
    rewrite_at: float = 0.5
    timeout_seconds: float = 8.0

    async def propose(self, original: str, recent: list[str], configurable: dict):
        try:
            context = self.context(configurable) if self.context is not None else ""
            user = enhancer_prompt(original, recent, context or "")
            system = f"{self.instructions}\n\n{ENHANCER_FORMAT}"
            async with asyncio.timeout(self.timeout_seconds):
                reply = await complete(self.model, system, user, task="prompt_enhancer")
        except Exception:
            log.warning("enhancer: no proposal", exc_info=True)
            return None
        return parse_proposal(reply)


__all__ = [
    "ENHANCER_FORMAT",
    "ENHANCER_INSTRUCTIONS",
    "ModelEnhancer",
    "Proposal",
    "enhancer_prompt",
    "parse_proposal",
]
