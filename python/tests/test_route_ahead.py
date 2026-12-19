"""Route ahead (SPEC §18.1): the first call starts while the router decides."""

import asyncio
import time
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from agentruntime.aux_model import AuxModel
from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits, Route
from agentruntime.runner import pending_interrupt
from agentruntime.runtime import Resume
from agentruntime.testing import ScriptedChatModel, StaticModels, make_host
from agentruntime.threads import MemoryThreadStore
from agentruntime.titles import Titles


class SlowRouter:
    def __init__(self, effort, seconds, rewrite=None):
        self.effort, self.seconds, self.rewrite, self.answered_at = effort, seconds, rewrite, 0.0

    async def route(self, text, requested, configurable):
        await asyncio.sleep(self.seconds)
        self.answered_at = time.perf_counter()
        return Route(self.effort, rewrite=self.rewrite) if self.effort else None


class SlowEnhancer:
    def __init__(self, proposal, seconds):
        self.proposal, self.seconds, self.asked, self.answered_at = proposal, seconds, 0, 0.0

    async def propose(self, original, recent, configurable):
        self.asked += 1
        await asyncio.sleep(self.seconds)
        self.answered_at = time.perf_counter()
        return SimpleNamespace(
            needs_enhancement=bool(self.proposal),
            enhanced_prompt=self.proposal or "",
            rationale="named the lease" if self.proposal else "",
        )


class TimedModel(ScriptedChatModel):
    started_at: list = []

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self.started_at.append(time.perf_counter())
        return await super()._agenerate(messages, stop, run_manager, **kwargs)


async def _run(host, features=None):
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    config = {
        "configurable": {
            "thread_id": "t",
            "run_id": "r1",
            "effort": "fast",
            "features": features or {},
        }
    }
    seen = []
    async for kind, payload in runtime.astream(
        {"messages": [HumanMessage("What is the rent?")]}, config
    ):
        seen.append((kind, payload, time.perf_counter()))
    await runtime.settled(5)
    return seen, (await runtime.aget_state(config)).values


def _custom(seen, type_):
    return [p for k, p, _ in seen if k == "custom" and p.get("type") == type_]


async def test_the_first_call_starts_before_the_router_answers_and_shows_after():
    model = TimedModel(responses=[AIMessage("4,250 a month.")], latency=0.01, started_at=[])
    router = SlowRouter("fast", 0.06)
    host = make_host(model, router=router, limits=EngineLimits(route_ahead=True))

    seen, values = await _run(host)

    assert len(model.calls) == 1
    assert model.started_at[0] < router.answered_at
    tokens = [(p, at) for k, p, at in seen if k == "token"]
    assert "".join(p for p, _ in tokens) == "4,250 a month."
    assert tokens[0][1] >= router.answered_at
    assert values["effort"] == "fast" and values["routed_effort"] == "fast"
    assert _custom(seen, "effort_routed") == []


async def test_a_changed_effort_cancels_the_first_call_and_starts_again():
    model = TimedModel(
        responses=[AIMessage("A thought-through answer.")], latency=0.05, started_at=[]
    )
    router = SlowRouter("thinking", 0.01)
    titler = ScriptedChatModel(responses=[AIMessage("Monthly rent")])

    async def save(configurable, title):
        pass

    titles = Titles(AuxModel(StaticModels(titler), "aux"), save)
    host = make_host(model, router=router, titles=titles, limits=EngineLimits(route_ahead=True))

    seen, values = await _run(host)

    assert "".join(p for k, p, _ in seen if k == "token") == "A thought-through answer."
    assert len(model.started_at) == 2 and len(model.calls) == 1
    assert _custom(seen, "effort_routed") == [
        {"type": "effort_routed", "requested": "fast", "effort": "thinking"}
    ]
    assert len(_custom(seen, "model_start")) == 1
    assert values["effort"] == "thinking" and values["routed_effort"] == "thinking"
    assert len(titler.calls) == 1
    assert len(_custom(seen, "title")) == 1


async def test_no_answer_from_the_router_keeps_the_requested_effort():
    model = TimedModel(responses=[AIMessage("Hi.")], started_at=[])
    host = make_host(model, router=SlowRouter(None, 0.02), limits=EngineLimits(route_ahead=True))
    seen, values = await _run(host)
    assert [p for k, p, _ in seen if k == "token"] == ["Hi."]
    assert values["effort"] == "fast" and not values.get("routed_effort")


async def test_the_first_call_waits_for_the_enhancer_too_and_is_kept_without_a_proposal():
    model = TimedModel(responses=[AIMessage("4,250 a month.")], latency=0.01, started_at=[])
    router = SlowRouter("fast", 0.02)
    enhancer = SlowEnhancer(None, 0.04)
    host = make_host(model, router=router, limits=EngineLimits(route_ahead=True), enhancer=enhancer)

    seen, values = await _run(host, {"prompt_enhancer": True})

    assert len(model.calls) == 1
    assert model.started_at[0] < router.answered_at
    assert enhancer.asked == 1
    tokens = [(p, at) for k, p, at in seen if k == "token"]
    assert "".join(p for p, _ in tokens) == "4,250 a month."
    assert tokens[0][1] >= enhancer.answered_at
    assert values["prompt_enhancement"]["status"] == "resolved"


async def test_a_proposed_rewrite_cancels_the_first_call_and_the_accepted_one_is_answered():
    model = TimedModel(responses=[AIMessage("4,250 a month.")], latency=0.05, started_at=[])
    titler = ScriptedChatModel(responses=[AIMessage("Monthly rent")])

    async def save(configurable, title):
        pass

    host = make_host(
        model,
        router=SlowRouter("fast", 0.01),
        limits=EngineLimits(route_ahead=True),
        enhancer=SlowEnhancer("What is the monthly rent under the 2023 lease?", 0.01),
        titles=Titles(AuxModel(StaticModels(titler), "aux"), save),
    )
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    config = {
        "configurable": {
            "thread_id": "t",
            "run_id": "r1",
            "effort": "fast",
            "features": {"prompt_enhancer": True},
        }
    }
    seen = [
        kind
        async for kind, _ in runtime.astream(
            {"messages": [HumanMessage("What is the rent?")]}, config
        )
    ]

    assert "token" not in seen
    assert "2023 lease" in (await pending_interrupt(runtime, config))["prompt"]

    await runtime.ainvoke(Resume({"accepted": True}), config)
    await runtime.settled(5)
    assert len(model.started_at) == 2 and len(model.calls) == 1
    assert model.calls[0][1].content == "What is the monthly rent under the 2023 lease?"
    values = (await runtime.aget_state(config)).values
    assert values["messages"][-1].content == "4,250 a month."
    assert len(titler.calls) == 1


async def test_the_enhancer_is_skipped_when_the_router_says_no_rewrite():
    model = TimedModel(responses=[AIMessage("Hi.")], started_at=[])
    enhancer = SlowEnhancer("Hello there", 0.01)
    host = make_host(
        model,
        router=SlowRouter("fast", 0.01, rewrite="no"),
        limits=EngineLimits(route_ahead=True),
        enhancer=enhancer,
    )
    seen, _ = await _run(host, {"prompt_enhancer": True})
    assert enhancer.asked == 0
    assert [p for k, p, _ in seen if k == "token"] == ["Hi."]
