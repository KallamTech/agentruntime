"""The provider's reasoning text ("thinking"), streamed as ``thinking`` events.

Not to be confused with the ``reasoning`` event, which is the narration
the model writes in its visible answer alongside tool calls. Thinking is
what the provider returns about its hidden reasoning: OpenAI-compatible
proxies send ``reasoning_content`` deltas, the Responses API and Anthropic
send ``reasoning`` / ``thinking`` content blocks. It is shown, not kept:
the engine drops it from the saved message.
"""

from __future__ import annotations

from typing import Any

# Where ``FallbackSafeChatOpenAI`` keeps the deltas langchain-openai drops.
THINKING_KEY = "reasoning_content"


def _block_text(block: dict) -> str:
    kind = block.get("type")
    if kind == "thinking":
        return str(block.get("thinking") or "")
    if kind == "reasoning":
        summary = block.get("summary")
        if isinstance(summary, list):
            return "".join(str(s.get("text") or "") for s in summary if isinstance(s, dict))
        return str(block.get("reasoning") or block.get("text") or "")
    if kind == "reasoning_content":
        inner = block.get("reasoning_content")
        return str(inner.get("text") or "") if isinstance(inner, dict) else ""
    return ""


def thinking_of(message: Any) -> str:
    """The thinking text a message or message chunk carries; empty when none."""
    if message is None:
        return ""
    extra = getattr(message, "additional_kwargs", None) or {}
    text = extra.get(THINKING_KEY)
    parts = [text] if isinstance(text, str) else []
    content = getattr(message, "content", None)
    if isinstance(content, list):
        parts += [_block_text(b) for b in content if isinstance(b, dict)]
    return "".join(parts)


def without_thinking(message: Any) -> Any:
    """``message`` minus the thinking the engine streamed; thinking blocks a provider
    needs back (Anthropic, Responses) stay in the content."""
    extra = getattr(message, "additional_kwargs", None)
    if not extra or THINKING_KEY not in extra:
        return message
    kept = {k: v for k, v in extra.items() if k != THINKING_KEY}
    return message.model_copy(update={"additional_kwargs": kept})
