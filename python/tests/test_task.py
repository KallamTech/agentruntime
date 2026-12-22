"""Task mode: one-off runs, follow-up asks, structured results, pauses."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from agentruntime.host import EngineLimits
from agentruntime.modules import module_of
from agentruntime.task import SUBMIT_TOOL, Task, TaskSession, run_task
from agentruntime.testing import ScriptedChatModel, StaticModels, make_host, tool_call
from agentruntime.tools import ASK_USER, CALC


@tool
def search(query: str) -> str:
    """Search the documents."""
    return f"Found {query}."


DOCS = module_of("docs", [search])


class Dates(BaseModel):
    start: str
    end: str | None = None


def _host(*responses, **kwargs):
    model = ScriptedChatModel(responses=list(responses))
    return model, make_host(model, **kwargs)


async def test_a_task_runs_with_its_instructions_and_only_its_modules():
    model, host = _host(tool_call("search", "c1", query="lease"), AIMessage("A lease."))

    result = await run_task(host, Task(instructions="Summarize.", modules=[DOCS]), "The doc.")

    assert result.text == "A lease."
    assert model.bindings[0]["tools"] == ["search"]
    system = model.calls[0][0]
    assert isinstance(system, SystemMessage) and system.content == "Summarize."
    assert [type(m).__name__ for m in result.messages] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
    ]


async def test_a_task_without_modules_is_a_plain_call():
    model, host = _host(AIMessage("Short."))

    result = await run_task(host, Task(instructions="Summarize."), "The doc.")

    assert result.text == "Short."
    assert model.bindings == []
    assert len(model.calls) == 1


async def test_a_task_with_module_context_shows_it_for_each_prompt_and_without_none():
    from agentruntime.modules import ToolModule

    async def about(configurable, store, prompt):
        return f" About: {prompt} " if store == "kept" else ""

    echo = ToolModule("echo", build=lambda request: [], context=about)
    model, host = _host(AIMessage("1"), AIMessage("2"), AIMessage("3"))
    task = Task(instructions="Do.", modules=[echo], module_context=True)
    session = TaskSession(host, task, store="kept")
    await session.ask("first")
    await session.ask("second")
    await run_task(host, Task(instructions="Do.", modules=[echo]), "third")

    assert [call[-1].content for call in model.calls] == ["About: first", "About: second", "third"]


async def test_follow_up_asks_extend_the_same_conversation():
    """Each request starts with the whole previous one: what a prompt cache reuses."""
    model, host = _host(AIMessage("Short."), AIMessage("Long."))
    session = TaskSession(host, Task(instructions="Summarize."))

    first = await session.ask("The doc.")
    second = await session.ask("Now longer.")

    assert (first.text, second.text) == ("Short.", "Long.")
    sent_first, sent_second = (
        [m.content for m in call if not isinstance(m, SystemMessage)] for call in model.calls
    )
    assert sent_second[: len(sent_first)] == sent_first
    assert sent_second[len(sent_first) :] == ["Short.", "Now longer."]
    assert len(await session.messages()) == 4


async def test_structured_output_ends_on_the_submit_call():
    model, host = _host(tool_call(SUBMIT_TOOL, "s1", start="2024-01-02", end=None))

    result = await run_task(host, Task(instructions="Find the dates.", output=Dates), "Doc.")

    assert result.output == Dates(start="2024-01-02")
    assert len(model.calls) == 1
    assert model.bindings[0]["tools"] == [SUBMIT_TOOL]
    assert "call `submit_result`" in model.calls[0][0].content


async def test_an_invalid_submit_is_reported_and_retried():
    model, host = _host(
        tool_call(SUBMIT_TOOL, "s1", end="2024"),
        tool_call(SUBMIT_TOOL, "s2", start="2023"),
    )

    result = await run_task(host, Task(instructions="Dates.", output=Dates), "Doc.")

    assert result.output == Dates(start="2023")
    assert "start" in model.calls[1][-1].content


async def test_a_task_that_answers_in_prose_is_nudged_to_submit():
    model, host = _host(AIMessage("It starts in 2023."), tool_call(SUBMIT_TOOL, "s1", start="2023"))

    result = await run_task(host, Task(instructions="Dates.", output=Dates), "Doc.")

    assert result.output == Dates(start="2023")
    assert isinstance(model.calls[1][-1], HumanMessage)
    assert SUBMIT_TOOL in model.calls[1][-1].content


async def test_a_pinned_model_overrides_the_host_choice():
    chosen = []

    class Recording(StaticModels):
        def chat_model(self, model_id, effort):
            chosen.append((model_id, effort))
            return super().chat_model(model_id, effort)

    model = ScriptedChatModel(responses=[AIMessage("ok")])
    host = make_host(model, models=Recording(model))

    await run_task(host, Task(instructions="x", model="cheap", effort="fast"), "Doc.")

    assert chosen == [("cheap", "fast")]


async def test_a_task_may_pause_and_resume():
    model, host = _host(
        tool_call("ask_user", "q1", question="Which lease?"), AIMessage("The 2023 lease.")
    )
    session = TaskSession(host, Task(instructions="x", modules=[ASK_USER, CALC]))

    paused = await session.ask("Doc.")
    done = await session.resume("2023")

    assert paused.pause is not None and paused.text == ""
    assert done.text == "The 2023 lease."
    assert done.pause is None


async def test_usage_is_summed_over_the_asks_messages():
    reply = AIMessage(
        "ok",
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 5,
            "total_tokens": 105,
            "input_token_details": {"cache_read": 80},
        },
    )
    _, host = _host(reply)

    result = await run_task(host, Task(instructions="x"), "Doc.")

    assert result.usage == {
        "input_tokens": 100,
        "output_tokens": 5,
        "total_tokens": 105,
        "cached_tokens": 80,
    }


async def test_compaction_folds_into_a_running_summary_shown_later():
    from agentruntime.host import EngineLimits

    folded = []

    async def summarize(prior, dropped):
        folded.append((prior, [m.content for m in dropped]))
        return f"{prior}+{len(dropped)}"

    long = "x" * 4_000
    model, host = _host(
        tool_call("search", "c1", query=long),
        tool_call("search", "c2", query=long),
        tool_call("search", "c3", query="short"),
        AIMessage("Report."),
    )
    task = Task(
        instructions="Investigate.",
        modules=[DOCS],
        summarize=summarize,
        limits=EngineLimits(compact_threshold_tokens=2_000, keep_tokens=500),
    )

    result = await run_task(host, task, "Objective.")

    assert result.text == "Report."
    assert folded and folded[0][0] == ""
    last_call = model.calls[-1]
    assert last_call[1].content == "Objective."
    assert "## Findings so far" in last_call[-1].content


async def test_the_tasks_model_calls_are_reported_as_usage_events():
    from agentruntime.testing import captured_into

    reply = AIMessage(
        "ok",
        usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        response_metadata={"model_name": "cheap-1"},
    )
    _, host = _host(reply)
    events = []

    with captured_into(events):
        await run_task(host, Task(instructions="x", name="reader"), "Doc.")

    assert events == [
        {
            "type": "usage",
            "task": "reader",
            "model": "cheap-1",
            "input_tokens": 10,
            "output_tokens": 2,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
        }
    ]


async def test_a_failed_runs_calls_are_still_reported():
    import pytest

    from agentruntime.testing import captured_into

    first = AIMessage(
        "",
        tool_calls=[{"name": "search", "args": {"query": "q"}, "id": "s1"}],
        usage_metadata={"input_tokens": 7, "output_tokens": 1, "total_tokens": 8},
        response_metadata={"model_name": "cheap-1"},
    )
    model, host = _host(first)
    events = []

    with captured_into(events), pytest.raises(AssertionError):
        await run_task(
            host, Task(instructions="x", modules=[module_of("s", [search])], name="r"), "Q."
        )

    assert [e["input_tokens"] for e in events if e.get("type") == "usage"] == [7]


async def test_an_ask_answered_after_a_compaction_still_returns_its_answer():
    class Summary:
        async def summarize(self, summary, messages, *args, **kwargs):
            return "What came before."

    limits = EngineLimits(compact_threshold_tokens=1200, keep_tokens=300)
    replies = [AIMessage(f"answer {n} " + "word " * 400) for n in range(6)]
    model, host = _host(*replies, limits=limits, summarizer=Summary())
    session = TaskSession(host, Task(instructions="Answer."))

    texts = [(await session.ask(f"question {n} " + "word " * 400)).text for n in range(6)]

    assert [t.split(" word")[0] for t in texts] == [f"answer {n}" for n in range(6)]
    assert len(await session.messages()) < 12
