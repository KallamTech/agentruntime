"""What fills the context window of a model call, in tokens per part.

``breakdown`` measures the messages exactly as the model receives them (after
trimming, with the trailing note) plus the bound tools' schemas. Counts use
the engine's cl100k_base estimate, images by their size (``media``); the
provider's own ``input`` count differs by its message framing and image rule,
and ``cached`` says how much of it the prompt cache served.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from agentruntime.citations import CitationFormat
from agentruntime.compaction import _count_text, message_tokens
from agentruntime.media import media_parts, media_tokens
from agentruntime.message_sanitize import PAUSING_TOOLS, sanitize_tool_pairs
from agentruntime.runtime import per_run
from agentruntime.tool_result_stubs import trim_consumed_tool_results


def _tool_names(messages: Sequence[BaseMessage]) -> dict[str, str]:
    names: dict[str, str] = {}
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if isinstance(call, dict) and call.get("id"):
                names[call["id"]] = call.get("name") or "?"
    return names


def _tool_name(message: ToolMessage, names: dict[str, str]) -> str:
    return message.name or names.get(message.tool_call_id) or "?"


_NULL = {"type": "null"}
_SCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_MAPS = ("$defs", "definitions")
_SCHEMAS = ("items", "additionalProperties", "not")


def clean_schema(schema: Any) -> Any:
    """A tool's parameter schema without what tells the model nothing (SPEC §4)."""
    return _clean(schema, optional=False)


def _clean(schema: Any, *, optional: bool) -> Any:
    if not isinstance(schema, dict):
        return schema
    out: dict = {}
    for key, value in schema.items():
        if (key in ("title", "$schema") and isinstance(value, str)) or (
            key == "default" and value is None
        ):
            continue
        if key == "properties" and isinstance(value, dict):
            required = schema.get("required")
            required = set(required) if isinstance(required, list) else set()
            value = {
                name: _clean(sub, optional=name not in required) for name, sub in value.items()
            }
        elif key in _SCHEMAS and isinstance(value, dict):
            value = _clean(value, optional=False)
        elif (key in _SCHEMA_LISTS or key == "items") and isinstance(value, list):
            value = [_clean(sub, optional=False) for sub in value]
        elif key in _SCHEMA_MAPS and isinstance(value, dict):
            value = {name: _clean(sub, optional=False) for name, sub in value.items()}
        out[key] = value
    if not optional:
        return out
    types = out.get("type")
    if isinstance(types, list) and "null" in types and len(types) > 1:
        kept = [t for t in types if t != "null"]
        out["type"] = kept[0] if len(kept) == 1 else kept
    alternatives = out.get("anyOf")
    if isinstance(alternatives, list) and _NULL in alternatives and len(alternatives) > 1:
        kept = [a for a in alternatives if a != _NULL]
        if len(kept) == 1 and isinstance(kept[0], dict):
            return {**kept[0], **{k: v for k, v in out.items() if k != "anyOf"}}
        out["anyOf"] = kept
    return out


def tool_definition(tool: Any) -> dict | None:
    """``convert_to_openai_tool(tool)`` with its parameters cleaned (``clean_schema``), once per
    tool object in a run; None when it can't convert."""
    # Keyed by id; the entry holds the tool, so the id is not reused within the run.
    cache = per_run("tool_definitions", dict)
    hit = cache.get(id(tool))
    if hit is not None and hit[0] is tool:
        return hit[1]
    try:
        definition = convert_to_openai_tool(tool)
    except Exception:
        definition = None
    function = definition.get("function") if isinstance(definition, dict) else None
    if isinstance(function, dict) and isinstance(function.get("parameters"), dict):
        function = {**function, "parameters": clean_schema(function["parameters"])}
        definition = {**definition, "function": function}
    cache[id(tool)] = (tool, definition)
    return definition


def schema_tokens(tools: Sequence[Any]) -> dict[str, int]:
    """Tokens of each bound tool's definition (name, description, parameters), by tool name.

    Compact JSON: providers render definitions in their own, tighter format,
    so this stays an estimate; ``provider.unexplained`` shows what is left.
    """
    out: dict[str, int] = {}
    for tool in tools:
        definition = tool_definition(tool)
        if definition is None:
            continue
        function = definition["function"]
        out[function["name"]] = _count_text(json.dumps(function, separators=(",", ":")))
    return out


def breakdown(
    model_messages: Sequence[BaseMessage],
    *,
    note_parts: Sequence[tuple[str, str]] = (),
    untrimmed: Sequence[BaseMessage] | None = None,
    tools: Sequence[Any] = (),
) -> dict:
    """Token breakdown of one model call.

    ``model_messages`` is what is sent: the system prompt first and, when
    ``note_parts`` is given, the trailing note last. ``untrimmed`` is the same
    history before consumed tool results were trimmed, to report what trimming
    saved per tool.
    """
    names = _tool_names(model_messages)
    messages = list(model_messages)
    parts: dict[str, Any] = {
        "system_prompt": 0,
        "note": {},
        "user": 0,
        "assistant_text": 0,
        "tool_calls": 0,
        "tool_results": Counter(),
        "tool_schemas": 0,
        "images": 0,
    }
    media = 0
    largest: list[dict] = []

    if messages and isinstance(messages[0], SystemMessage):
        parts["system_prompt"] = message_tokens(messages.pop(0))
    if note_parts and messages and isinstance(messages[-1], SystemMessage):
        messages.pop()
        parts["note"] = {label: _count_text(text.strip()) for label, text in note_parts}

    for message in messages:
        images = media_tokens(message.content)
        tokens = message_tokens(message) - images
        parts["images"] += images
        media += len(media_parts(message.content))
        if isinstance(message, ToolMessage):
            name = _tool_name(message, names)
            parts["tool_results"][name] += tokens
            largest.append({"tool": name, "tokens": tokens})
        elif isinstance(message, AIMessage):
            calls = sum(
                _count_text(f"{c.get('name') or ''} {c.get('args') or {}}")
                for c in message.tool_calls or []
            )
            parts["tool_calls"] += calls
            parts["assistant_text"] += tokens - calls
        elif isinstance(message, HumanMessage):
            parts["user"] += tokens
        else:
            parts["note"]["other_system"] = parts["note"].get("other_system", 0) + tokens

    schemas = schema_tokens(tools)
    parts["tool_schemas"] = sum(schemas.values())

    trimmed: Counter = Counter()
    if untrimmed is not None:
        sent = {m.id: m for m in model_messages if isinstance(m, ToolMessage) and m.id}
        untrimmed_names = _tool_names(untrimmed)
        for original in untrimmed:
            if not isinstance(original, ToolMessage) or original.id not in sent:
                continue
            saved = message_tokens(original) - message_tokens(sent[original.id])
            if saved > 0:
                trimmed[_tool_name(original, untrimmed_names)] += saved

    parts["tool_results"] = dict(parts["tool_results"].most_common())
    total = (
        parts["system_prompt"]
        + sum(parts["note"].values())
        + parts["user"]
        + parts["assistant_text"]
        + parts["tool_calls"]
        + sum(parts["tool_results"].values())
        + parts["tool_schemas"]
        + parts["images"]
    )
    return {
        "estimated_tokens": total,
        "messages": len(model_messages),
        "parts": parts,
        "media_blocks": media,
        "trimmed_saved": dict(trimmed.most_common()),
        "largest_tool_results": sorted(largest, key=lambda r: -r["tokens"])[:5],
        "largest_tool_schemas": dict(Counter(schemas).most_common(5)),
    }


def with_provider_usage(window: dict, response: Any) -> dict:
    """Add the provider's counts, and how far its ``input`` is from the estimate."""
    usage = provider_usage(response)
    if usage:
        usage["unexplained"] = usage["input"] - window["estimated_tokens"]
    window["provider"] = usage
    return window


def provider_usage(response: Any) -> dict:
    """``input`` / ``cached`` / ``output`` / ``reasoning`` tokens the provider reported."""
    usage = getattr(response, "usage_metadata", None) or {}
    if not usage:
        return {}
    details_in = usage.get("input_token_details") or {}
    details_out = usage.get("output_token_details") or {}
    return {
        "input": usage.get("input_tokens", 0),
        "cached": details_in.get("cache_read", 0),
        "output": usage.get("output_tokens", 0),
        "reasoning": details_out.get("reasoning", 0),
    }


def for_thread(
    values: dict,
    *,
    trimmable: frozenset[str] = frozenset(),
    fmt: CitationFormat | None = None,
    pausing_tools: frozenset[str] | None = None,
    tools: Sequence[Any] = (),
) -> list[dict]:
    """The window of every model call a saved thread made, rebuilt from its state.

    Each AI message marks one call: the system prompt plus the history before
    it, sanitized and trimmed as the engine does. Note parts other than the
    stored memory context, and the host's own message preparation, are not in
    the state and are left out.
    """
    messages = list(values.get("messages") or [])
    system = values.get("system_prompt_stable") or ""
    memory = values.get("memory_context_stable") or ""
    fmt = fmt or CitationFormat()
    pausing = PAUSING_TOOLS if pausing_tools is None else pausing_tools
    windows = []
    for index, message in enumerate(messages):
        if not isinstance(message, AIMessage):
            continue
        history = sanitize_tool_pairs(messages[:index], pausing_tools=pausing)
        untrimmed = [SystemMessage(content=system), *history] if system else history
        sent = trim_consumed_tool_results(untrimmed, trimmable, fmt)
        note = [("memory", memory)] if memory else []
        if note:
            sent = [*sent, SystemMessage(content=memory.strip())]
        window = breakdown(sent, note_parts=note, untrimmed=untrimmed, tools=tools)
        window["call"] = len(windows) + 1
        windows.append(with_provider_usage(window, message))
    return windows
