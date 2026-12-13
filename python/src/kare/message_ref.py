"""Current assistant message id for a run.

A run starts with one assistant ``chat_messages`` row, but a mid-turn
user message splits it: the stream owner closes that row and opens a
new one. ``configurable`` is fixed for the life of a graph invocation,
so the id travels as a mutable ``{"id": ...}`` dict the stream owner
updates in place — same live-object pattern as ``run_interrupt_queue``.
"""

from __future__ import annotations

from typing import Any, Optional

REF_KEY = "assistant_message_ref"


def init_assistant_message_ref(configurable: dict, message_id: Optional[str]) -> dict:
    ref = {"id": str(message_id) if message_id else None}
    configurable[REF_KEY] = ref
    return ref


def current_assistant_message_id(configurable: Any) -> Optional[str]:
    if not isinstance(configurable, dict):
        return None
    ref = configurable.get(REF_KEY)
    if isinstance(ref, dict) and ref.get("id"):
        return ref["id"]
    return configurable.get("assistant_message_id")
