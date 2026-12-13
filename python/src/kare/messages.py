"""Messages as plain JSON: the thread document's form, shared with other implementations.

SPEC §6.3 describes it. Every implementation reads and writes the same JSON,
so a thread one of them saved, another can carry on.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

FORMAT = 1

_ROLES = {
    SystemMessage: "system",
    HumanMessage: "user",
    AIMessage: "assistant",
    ToolMessage: "tool",
}
_TYPES = {role: cls for cls, role in _ROLES.items()}
_PROVIDER_COPIES = ("tool_calls", "function_call")


class UnknownMessage(ValueError):
    """A stored message this format doesn't describe."""


def to_json(message: BaseMessage) -> dict:
    role = _ROLES.get(type(message))
    if role is None:
        raise UnknownMessage(f"cannot store a {type(message).__name__}")
    out: dict[str, Any] = {"role": role, "content": message.content}
    if message.id:
        out["id"] = message.id
    if message.name:
        out["name"] = message.name
    meta = {
        k: v
        for k, v in (message.additional_kwargs or {}).items()
        if k not in _PROVIDER_COPIES and v is not None
    }
    if meta:
        out["meta"] = meta
    if isinstance(message, AIMessage):
        if message.tool_calls:
            out["tool_calls"] = [
                {"id": c["id"], "name": c["name"], "args": c["args"]} for c in message.tool_calls
            ]
        if message.invalid_tool_calls:
            out["invalid_tool_calls"] = [
                {k: c.get(k) for k in ("id", "name", "args", "error")}
                for c in message.invalid_tool_calls
            ]
        if message.usage_metadata:
            out["usage"] = dict(message.usage_metadata)
        response = message.response_metadata or {}
        model = response.get("model_name") or response.get("model")
        if model:
            out["model"] = str(model)
        if response.get("finish_reason"):
            out["finish_reason"] = str(response["finish_reason"])
    if isinstance(message, ToolMessage):
        out["tool_call_id"] = message.tool_call_id
        if message.status == "error":
            out["status"] = "error"
    return out


def _check(condition: bool, what: str) -> None:
    if not condition:
        raise UnknownMessage(what)


def _is_tool_call(call: Any) -> bool:
    return (
        isinstance(call, dict)
        and isinstance(call.get("id"), str)
        and isinstance(call.get("name"), str)
        and isinstance(call.get("args"), dict)
    )


def from_json(data: dict) -> BaseMessage:
    _check(isinstance(data, dict), f"a stored message is an object, not {type(data).__name__}")
    cls = _TYPES.get(data.get("role"))
    if cls is None:
        raise UnknownMessage(f"unknown message role {data.get('role')!r}")
    content = data.get("content", "")
    _check(
        isinstance(content, (str, list)), f"message content is text or parts, not {content!r:.80}"
    )
    fields: dict[str, Any] = {
        "content": content,
        "additional_kwargs": dict(data.get("meta") or {}),
    }
    if data.get("id"):
        fields["id"] = data["id"]
    if data.get("name"):
        fields["name"] = data["name"]
    if cls is AIMessage:
        calls = data.get("tool_calls") or []
        invalid = data.get("invalid_tool_calls") or []
        _check(
            isinstance(calls, list) and all(_is_tool_call(c) for c in calls),
            "a tool call has an id, a name and args",
        )
        _check(
            isinstance(invalid, list) and all(isinstance(c, dict) for c in invalid),
            "an invalid tool call is an object",
        )
        fields["tool_calls"] = [
            {"id": c["id"], "name": c["name"], "args": c["args"], "type": "tool_call"}
            for c in calls
        ]
        fields["invalid_tool_calls"] = [{**c, "type": "invalid_tool_call"} for c in invalid]
        if data.get("usage"):
            fields["usage_metadata"] = data["usage"]
        response = {}
        if data.get("model"):
            response["model_name"] = data["model"]
        if data.get("finish_reason"):
            response["finish_reason"] = data["finish_reason"]
        fields["response_metadata"] = response
    if cls is ToolMessage:
        _check(isinstance(data.get("tool_call_id"), str), "a tool result has its tool_call_id")
        fields["tool_call_id"] = data["tool_call_id"]
        if data.get("status") == "error":
            fields["status"] = "error"
    return cls(**fields)
