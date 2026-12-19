"""The provider's reasoning text streams as ``thinking`` events and is not saved."""

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk

from agentruntime.adapters.openai_chat import FallbackSafeChatOpenAI
from agentruntime.events import EVENT_TYPES, conforms
from agentruntime.graph import create_agent_runtime
from agentruntime.testing import RecordingRunStore, ScriptedChatModel, make_host
from agentruntime.thinking import THINKING_KEY, thinking_of, without_thinking
from agentruntime.threads import MemoryThreadStore

CONFIG = {"configurable": {"thread_id": "t"}}


class StreamingModel(ScriptedChatModel):
    """Streams the scripted reply: its thinking, then its text, one piece per chunk."""

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        reply = self.responses.pop(0)
        thinking = reply.additional_kwargs.get(THINKING_KEY, "")
        pieces = [AIMessageChunk(content="", additional_kwargs={THINKING_KEY: t}) for t in thinking]
        pieces += [AIMessageChunk(content=c) for c in reply.content]
        for piece in pieces:
            chunk = ChatGenerationChunk(message=piece)
            if run_manager:
                await run_manager.on_llm_new_token(piece.content, chunk=chunk)
            yield chunk


async def _turn(model):
    events = []
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model))
    async for kind, payload in runtime.astream({"messages": [HumanMessage("Q")]}, CONFIG):
        if kind == "custom" and payload.get("type") == "thinking":
            events.append(payload)
    state = await runtime.aget_state(CONFIG)
    return events, state.values["messages"][-1]


async def test_streamed_thinking_becomes_events_and_leaves_the_saved_answer():
    model = StreamingModel(responses=[AIMessage("ok", additional_kwargs={THINKING_KEY: "abc"})])

    events, answer = await _turn(model)

    assert [e["delta"] for e in events] == ["a", "b", "c"]
    assert all(conforms(e, EVENT_TYPES["thinking"]) == [] for e in events)
    assert answer.content == "ok"
    assert THINKING_KEY not in answer.additional_kwargs


async def test_a_model_that_does_not_stream_sends_its_thinking_at_once():
    model = ScriptedChatModel(responses=[AIMessage("ok", additional_kwargs={THINKING_KEY: "hm"})])

    events, answer = await _turn(model)

    assert [e["delta"] for e in events] == ["hm"]
    assert THINKING_KEY not in answer.additional_kwargs


def test_thinking_blocks_from_each_provider_shape():
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": "A."},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "B."}]},
            {"type": "reasoning_content", "reasoning_content": {"text": "C."}},
            {"type": "text", "text": "answer"},
        ]
    )

    assert thinking_of(message) == "A.B.C."
    assert without_thinking(message) is message


def test_the_openai_client_keeps_reasoning_deltas():
    client = FallbackSafeChatOpenAI(model="m", api_key="k", base_url="http://localhost:1")
    chunk = {
        "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "Hmm"}}],
        "model": "m",
    }

    generation = client._convert_chunk_to_generation_chunk(chunk, AIMessageChunk, {})

    assert generation.message.additional_kwargs[THINKING_KEY] == "Hmm"


async def test_the_thinking_is_kept_on_the_assistant_message_for_a_reload():
    runs = RecordingRunStore()
    model = StreamingModel(responses=[AIMessage("ok", additional_kwargs={THINKING_KEY: "abc"})])
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model, runs=runs))
    config = {"configurable": {"thread_id": "t", "assistant_message_id": "m1"}}

    await runtime.ainvoke({"messages": [HumanMessage("Q")]}, config)

    assert runs.message_reasoning == {"m1": ["abc"]}
