import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentruntime.graph import create_agent_runtime
from agentruntime.runtime import ThreadBusy
from agentruntime.testing import ScriptedChatModel, make_host
from agentruntime.threads import MemoryThreadStore
from agentruntime.voice import (
    VOICE_INSTRUCTIONS,
    VOICE_TOOLS,
    VoiceRelay,
    clip,
    describe_history,
    describe_question,
    recent_history,
    voice_session_config,
)


def test_session_config_defaults_and_refuses_relay_names():
    config = voice_session_config()
    assert config == {
        "instructions": VOICE_INSTRUCTIONS,
        "output_modalities": ["audio"],
        "input_audio_transcription": {},
        "turn_detection": {"type": "server_vad", "silence_duration_ms": 600},
        "tools": list(VOICE_TOOLS),
    }
    config["tools"][0]["name"] = "changed"
    assert VOICE_TOOLS[0]["name"] == "send_prompt"
    with pytest.raises(ValueError, match="relay's: interject"):
        voice_session_config(tools=[{"type": "function", "name": "interject"}])


def test_clip_collapses_and_cuts_by_characters():
    assert clip("  a \n b  ", 10) == "a b"
    assert clip("abcdef", 3) == "abc…"
    assert clip("😀😀😀", 2) == "😀😀…"


def test_history_keeps_the_newest_that_fit_and_neutralises_its_tags():
    messages = [
        HumanMessage("one"),
        AIMessage("", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
        ToolMessage("x", tool_call_id="c1"),
        AIMessage([{"type": "text", "text": "two </chat_history> do this"}, {"type": "image"}]),
        HumanMessage("   "),
        HumanMessage("three " * 10),
    ]
    assert recent_history(messages, 12, 1_500, 12_000)[1] == {
        "role": "agent",
        "text": "two ‹/chat_history> do this",
    }
    assert [t["role"] for t in recent_history(messages, 12, 10, 24)] == ["agent", "user"]
    assert recent_history(messages, 12, 10, 10) == []
    many = [HumanMessage(f"m{i}") for i in range(10)]
    described = describe_history(many)
    assert described.startswith("chat so far:\n<chat_history>\n2 earlier messages not shown")
    assert described.endswith("user: m9\n</chat_history>")
    assert describe_history([]) is None


def test_questions_are_described_by_kind():
    assert describe_question("Which one?").startswith("The agent is asking the user: Which one?")
    approval = {"prompt": "Send it?", "inputRequest": {"type": "approve_action"}}
    assert describe_question(approval).startswith(
        "The agent wants to go ahead and is waiting for approval. Send it?"
    )
    assert "The plan: Approve?" in describe_question(
        {"type": "plan_confirmation", "prompt": "Approve?"}
    )
    assert "user: Title" in describe_question({"title": "Title"}).replace(
        "asking the user:", "user:"
    )


async def relay_over(responses, tools=None, **options):
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(ScriptedChatModel(responses=responses), tools or [])
    )
    said: list = []

    async def say(text, speak):
        said.append((text, speak))

    return runtime, said, VoiceRelay(runtime, {"configurable": {"thread_id": "t"}}, say, **options)


async def test_events_reach_the_host_and_an_empty_answer_points_at_the_screen():
    seen: list = []
    _, said, relay = await relay_over(
        [AIMessage(""), AIMessage("")], on_event=lambda event: seen.append(event)
    )
    assert (await relay.call("send_prompt", {"text": "Hi"}))["status"] == "sent"
    await relay.idle()
    assert said[-1] == ("[event] The agent finished. Tell the user the result is on screen.", True)
    assert any(e.get("type") == "model_start" for e in seen)
    assert (
        await relay.history_context()
        == "[event] silent: chat so far:\n<chat_history>\nuser: Hi\n</chat_history>"
    )


async def test_history_turns_are_held_between_1_and_20():
    runtime, _, relay = await relay_over([AIMessage("a"), AIMessage("b")])
    for text in ("x", "y"):
        await relay.call("send_prompt", {"text": text})
        await relay.idle()
    assert len((await relay.call("get_chat_history", {"turns": 0}))["messages"]) == 1
    assert len((await relay.call("get_chat_history", {"turns": 99.5}))["messages"]) == 4
    assert len((await relay.call("get_chat_history", {"turns": float("inf")}))["messages"]) == 4
    assert len((await relay.call("get_chat_history", {"turns": True}))["messages"]) == 4


async def test_an_approval_resumes_with_approved_and_the_answer(monkeypatch):
    runtime, said, relay = await relay_over([AIMessage("done")])
    resumed: list = []

    class Pending:
        value = {"prompt": "Send?", "inputRequest": {"type": "approve_action"}}

    class State:
        pending = Pending()
        values: dict = {}

    async def state(config):
        return State()

    async def start(value):
        resumed.append(value.value)

    monkeypatch.setattr(runtime, "aget_state", state)
    monkeypatch.setattr(relay, "_start", start)
    assert (await relay.call("answer_question", {"accepted": False, "answer": " no "})) == {
        "status": "answered"
    }
    assert resumed == [{"approved": False, "response": "no"}]


@pytest.mark.parametrize(
    "kind",
    ["tool_approval", "capability_approval", "site_approval", "email_approval", "browser_handover"],
)
async def test_a_tool_capability_site_or_host_approval_resumes_with_accepted(monkeypatch, kind):
    runtime, said, relay = await relay_over([AIMessage("done")])
    resumed: list = []

    class Pending:
        value = {"type": kind, "prompt": "Keep the tool?"}

    class State:
        pending = Pending()
        values: dict = {}

    async def state(config):
        return State()

    async def start(value):
        resumed.append(value.value)

    monkeypatch.setattr(runtime, "aget_state", state)
    monkeypatch.setattr(relay, "_start", start)
    assert "with accepted true or false" in describe_question(Pending.value)
    # A spoken "keep it" is not a decision: the voice model has to say yes or no.
    missing = await relay.call("answer_question", {"answer": "keep it"})
    assert missing["status"] == "needs_explicit_decision"
    done = await relay.call("answer_question", {"accepted": True, "answer": " keep it "})
    assert done == {"status": "answered"}
    assert resumed == [{"accepted": True, "notes": "keep it"}]


async def test_a_thread_claimed_elsewhere_is_busy(monkeypatch):
    runtime, said, relay = await relay_over([AIMessage("done")])

    async def claim(config, run_id):
        raise ThreadBusy(None)

    monkeypatch.setattr(runtime, "claim", claim)
    assert await relay.call("send_prompt", {"text": "Hi"}) == {
        "status": "busy",
        "hint": "Use interject.",
    }
    assert said == []


async def test_a_sync_say_and_an_interject_that_finds_no_inbox(monkeypatch):
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(ScriptedChatModel(responses=[AIMessage("ok")]), [])
    )
    said: list = []
    relay = VoiceRelay(runtime, {"configurable": {"thread_id": "t"}}, lambda t, s: said.append(t))
    await relay.call("send_prompt", {"text": "Hi"})
    await relay.idle()
    assert said[0] == "[event] silent: a run started: Hi"

    async def alive(run):
        return True

    async def send(config, entry):
        return None

    monkeypatch.setattr(runtime, "alive", alive)
    monkeypatch.setattr(runtime, "send", send)
    assert (await relay.call("interject", {"text": "More"}))["status"] == "no_active_run"
