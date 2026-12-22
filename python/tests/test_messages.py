"""The thread document's message JSON (SPEC §6.3)."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agentruntime.graph import create_agent_runtime
from agentruntime.messages import UnknownMessage, from_json, to_json
from agentruntime.testing import ScriptedChatModel, make_host
from agentruntime.threads import MemoryThreadStore, UnknownFormat


def _round_trip(message):
    data = json.loads(json.dumps(to_json(message)))
    return data, from_json(data)


def test_a_user_message_keeps_its_id_parts_and_host_keys():
    message = HumanMessage(
        id="u1",
        content=[
            {"type": "text", "text": "Look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ],
        additional_kwargs={"message_id": "m-9"},
    )
    data, back = _round_trip(message)
    assert data == {
        "role": "user",
        "id": "u1",
        "content": message.content,
        "meta": {"message_id": "m-9"},
    }
    assert back == message


def test_a_message_stored_without_an_id_is_read_without_one():
    for data in (
        {"role": "system", "content": "Rules."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "tool", "content": "Found.", "tool_call_id": "c1"},
    ):
        assert from_json(data).id is None
        assert to_json(from_json(data)) == data


def test_an_assistant_message_keeps_calls_usage_and_model():
    message = AIMessage(
        id="a1",
        content=[{"type": "thinking", "thinking": "hm", "signature": "s"}, "Here."],
        tool_calls=[{"id": "c1", "name": "search", "args": {"q": "lease"}, "type": "tool_call"}],
        invalid_tool_calls=[
            {
                "id": "c2",
                "name": "read",
                "args": "{bad",
                "error": "not JSON",
                "type": "invalid_tool_call",
            }
        ],
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
            "input_token_details": {"cache_read": 8},
        },
        response_metadata={"model_name": "model-a", "finish_reason": "tool_calls", "id": "x"},
        additional_kwargs={"tool_calls": [{"raw": True}], "refusal": None},
    )
    data, back = _round_trip(message)
    assert data == {
        "role": "assistant",
        "id": "a1",
        "content": message.content,
        "tool_calls": [{"id": "c1", "name": "search", "args": {"q": "lease"}}],
        "invalid_tool_calls": [{"id": "c2", "name": "read", "args": "{bad", "error": "not JSON"}],
        "usage": message.usage_metadata,
        "model": "model-a",
        "finish_reason": "tool_calls",
    }
    assert back.tool_calls == message.tool_calls
    assert back.invalid_tool_calls == message.invalid_tool_calls
    assert back.usage_metadata == message.usage_metadata
    assert back.response_metadata == {"model_name": "model-a", "finish_reason": "tool_calls"}
    assert back.additional_kwargs == {}


def test_a_tool_result_keeps_its_call_and_error_status():
    ok = ToolMessage(id="t1", content="Found.", tool_call_id="c1", name="search")
    failed = ToolMessage(content="Error", tool_call_id="c2", name="read", status="error")
    job = ToolMessage(
        content="[Background job c3 (research) finished]",
        tool_call_id="c3_result",
        name="research",
        additional_kwargs={"job_id": "c3"},
    )
    assert _round_trip(ok)[0] == {
        "role": "tool",
        "id": "t1",
        "content": "Found.",
        "name": "search",
        "tool_call_id": "c1",
    }
    assert _round_trip(failed)[0]["status"] == "error"
    assert _round_trip(failed)[1].status == "error"
    assert _round_trip(job)[1].additional_kwargs == {"job_id": "c3"}
    assert _round_trip(ok)[1] == ok


def test_a_system_message_round_trips():
    assert _round_trip(SystemMessage(content="Rules."))[1] == SystemMessage(content="Rules.")


def test_unknown_roles_fail_loudly():
    with pytest.raises(UnknownMessage):
        from_json({"type": "human", "data": {"content": "old"}})


def test_malformed_messages_fail_loudly():
    with pytest.raises(UnknownMessage):
        from_json({"role": "tool", "content": "x", "name": "search"})
    with pytest.raises(UnknownMessage):
        from_json({"role": "assistant", "content": "", "tool_calls": [{"name": "search"}]})
    with pytest.raises(UnknownMessage):
        from_json({"role": "assistant", "content": "", "invalid_tool_calls": ["bad"]})
    with pytest.raises(UnknownMessage):
        from_json({"role": "user", "content": 7})
    with pytest.raises(UnknownMessage):
        from_json(["user", "x"])


async def test_a_thread_saved_in_another_format_is_refused():
    store = MemoryThreadStore()
    await store.save("t", json.dumps({"values": {"messages": []}, "next": "end"}), 1)
    runtime = create_agent_runtime(store, host=make_host(ScriptedChatModel(responses=[])))
    with pytest.raises(UnknownFormat):
        await runtime.aget_state({"configurable": {"thread_id": "t"}})
