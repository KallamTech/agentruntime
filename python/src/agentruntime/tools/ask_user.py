"""``ask_user`` HITL tool.

Lets the agent stop mid-turn and ask the user a clarifying question
when there is real ambiguity it cannot resolve from the case context
or its tools. The tool pauses the run with ``interrupt``, whose payload
the SSE manager turns into an ``input_request`` agent_interrupts row
plus an SSE event; the frontend renders the input banner; the user's
text comes back as the tool's return value.

Use sparingly — pausing has a real cost. The system prompt steers the
agent to call this only when guessing would be worse than asking.
"""

from __future__ import annotations

from typing import Annotated

from langchain_core.tools import InjectedToolCallId, tool

from agentruntime.runtime import interrupt


def create_ask_user_tool():
    """Build the ``ask_user`` tool. Stateless — no factory args needed."""

    @tool
    def ask_user(
        question: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> str:
        """Ask the user a clarifying question and pause until they answer.

        Use ONLY when you genuinely cannot disambiguate between
        meaningfully different paths from context, for example when
        the user referred to "the contract" and there are several, or
        when a destructive action depends on which document they meant.
        Do NOT use for stylistic preferences, restatements, or anything
        you can answer reasonably from context; guessing is cheaper
        than pausing for those.

        Args:
            question: A short, specific question. Include the
                concrete options when relevant (e.g.,
                ``"Did you mean the NDA or the MSA?"``).
                One question at a time.

        Returns:
            The user's free-text response. Resume your work using it.
        """
        prompt = (question or "").strip() or "Please clarify."
        payload = {
            "type": "input_request",
            "title": "Question for you",
            "prompt": prompt,
            "tool_call_id": tool_call_id,
            "inputRequest": {
                "type": "text",
                "field": "response",
                "prompt": prompt,
                "modifyPlaceholder": "Your answer...",
            },
        }
        response = interrupt(payload)

        if isinstance(response, dict):
            for key in ("response", "answer", "notes"):
                value = response.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return ""
        if isinstance(response, str):
            return response.strip()
        return ""

    return ask_user
