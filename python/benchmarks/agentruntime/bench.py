"""Engine benchmark cases and the code that times them.

Two kinds of case:

- ``micro``: one engine function on a realistic input (token counting, pairing
  repair, citation rewriting, …). Timed directly.
- ``turn``: a whole turn through the compiled graph with a scripted model and
  in-memory tools, timed under :func:`agentruntime.profiling.profile_turn` so
  each run also reports how much was model, tool, host and engine time. With
  zero model latency the wall time is all engine + runtime + thread store.
"""

from __future__ import annotations

import asyncio
import gc
import json
import statistics
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agentruntime import compaction
from agentruntime.citations import CitationFormat, SourceCollector, finalize_inline_citations
from agentruntime.graph import create_agent_runtime
from agentruntime.host import ToolPolicy
from agentruntime.message_sanitize import sanitize_tool_pairs
from agentruntime.number_verify import verify_answer_numbers
from agentruntime.profiling import profile_turn
from agentruntime.retrieved_context import RetrievedContext
from agentruntime.testing import ScriptedChatModel, make_host
from agentruntime.threads import MemoryThreadStore, decode, encode
from agentruntime.tool_result_stubs import trim_consumed_tool_results
from agentruntime.url_canonical import canonicalize
from benchmarks.agentruntime import workloads as w

FMT = CitationFormat()
TRIMMABLE = frozenset({"search"})


@dataclass
class Settings:
    repeat: int = 15
    warmup: int = 2
    model_latency_ms: float = 0.0
    threads: Callable[[], Awaitable] | None = None


@dataclass
class Result:
    name: str
    group: str
    runs_ms: list[float]
    profile_ms: dict[str, float] = field(default_factory=dict)
    peak_kib: float | None = None
    rounds: int | None = None

    def stats(self) -> dict:
        runs = sorted(self.runs_ms)
        p95 = runs[min(len(runs) - 1, round(0.95 * (len(runs) - 1)))]
        out = {
            "group": self.group,
            "n": len(runs),
            "median_ms": round(statistics.median(runs), 3),
            "p95_ms": round(p95, 3),
            "min_ms": round(runs[0], 3),
        }
        if self.profile_ms:
            out["profile_median_ms"] = self.profile_ms
            if self.rounds:
                # Engine code plus runtime scheduling: the CPU a rewrite would replace.
                out["engine_ms_per_model_call"] = round(
                    (self.profile_ms["engine_ms"] + self.profile_ms["unattributed_ms"])
                    / self.rounds,
                    3,
                )
                out["checkpoint_ms_per_model_call"] = round(
                    self.profile_ms["checkpoint_ms"] / self.rounds, 3
                )
        if self.peak_kib is not None:
            out["peak_kib"] = round(self.peak_kib, 1)
        return out


# ---------------------------------------------------------------- micro cases


def _micro_cases() -> dict[str, Callable[[], Callable[[], object]]]:
    """name -> setup; setup builds the input once and returns the timed callable."""

    def tokens(cold: bool):
        def setup():
            messages = w.history(rounds=40, result_chars=6000, turns=3)

            def run():
                if cold:
                    compaction._count_text_cached.cache_clear()
                return compaction.total_tokens(messages)

            return run

        return setup

    def big_results():
        messages = w.history(rounds=12, result_chars=45_000)
        return lambda: compaction.total_tokens(messages)

    def find_cut():
        messages = w.history(rounds=60, result_chars=12_000, turns=4)
        return lambda: compaction.find_cut_point(messages)

    def sanitize():
        messages = w.history(rounds=100, result_chars=2000, turns=4)
        return lambda: sanitize_tool_pairs(messages)

    def trim():
        messages = w.history(rounds=30, result_chars=20_000, turns=2)
        return lambda: trim_consumed_tool_results(messages, TRIMMABLE, FMT)

    def extract():
        text = "\n".join(w.search_result(d, 10, 2000, d) for d in range(1, 21))

        def run():
            SourceCollector(fmt=FMT).extract_document_sources(text)

        return run

    def finalize():
        answer, rows = w.cited_answer(300), w.sources(500)
        return lambda: finalize_inline_citations(answer, list(rows), fmt=FMT)

    def numbers():
        messages = w.history(rounds=20, result_chars=10_000)
        answer = w.prose(20_000, seed=7)
        return lambda: verify_answer_numbers(answer, messages)

    def urls():
        items = w.urls(1000)
        return lambda: [canonicalize(u) for u in items]

    def retrieved_context():
        ctx = RetrievedContext()
        for i in range(1000):
            ctx.register(f"chunk:{i}", kind="chunk", label=f"[Document {i}, Page 1]")
        state = ctx.serialize()
        return lambda: RetrievedContext.from_state(state).serialize()

    def checkpoint_serialize():
        state = {"messages": w.history(rounds=60, result_chars=8000, turns=3)}
        return lambda: decode(json.loads(json.dumps(encode(state))))

    return {
        "tokens.history_cold": tokens(cold=True),
        "tokens.history_warm": tokens(cold=False),
        "tokens.big_results_uncached": big_results,
        "compaction.find_cut_point": find_cut,
        "sanitize.400_messages": sanitize,
        "trim.long_history": trim,
        "citations.extract_200_pages": extract,
        "citations.finalize_300_cites": finalize,
        "number_verify.20k_answer": numbers,
        "url.canonicalize_1000": urls,
        "retrieved_context.roundtrip_1000": retrieved_context,
        "checkpoint.serde_roundtrip": checkpoint_serialize,
    }


def run_micro(name: str, setup: Callable, settings: Settings, memory: bool) -> Result:
    fn = setup()
    for _ in range(settings.warmup):
        fn()
    runs = []
    for _ in range(settings.repeat):
        gc.collect()
        start = time.perf_counter()
        fn()
        runs.append((time.perf_counter() - start) * 1000)
    peak = None
    if memory:
        tracemalloc.start()
        fn()
        peak = tracemalloc.get_traced_memory()[1] / 1024
        tracemalloc.stop()
    return Result(name, "micro", runs, peak_kib=peak)


# ----------------------------------------------------------------- turn cases


@dataclass(frozen=True)
class TurnSpec:
    rounds: int
    parallel: int = 1
    result_chars: int = 4000
    prior_rounds: int = 0
    prior_turns: int = 0


TURNS = {
    "turn.answer_only": TurnSpec(rounds=0),
    "turn.10_tool_rounds": TurnSpec(rounds=10),
    "turn.40_tool_rounds": TurnSpec(rounds=40),
    "turn.5_rounds_x_8_parallel": TurnSpec(rounds=5, parallel=8),
    "turn.5_rounds_long_history": TurnSpec(
        rounds=5, prior_rounds=30, prior_turns=4, result_chars=6000
    ),
    "turn.5_rounds_big_results": TurnSpec(rounds=5, result_chars=45_000),
}


def _turn_model(spec: TurnSpec, latency: float) -> ScriptedChatModel:
    responses = []
    for r in range(spec.rounds):
        responses.append(
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search", "args": {"query": f"r{r}p{p}"}, "id": f"r{r}p{p}"}
                    for p in range(spec.parallel)
                ],
            )
        )
    responses.append(AIMessage(content=w.cited_answer(20, seed=spec.rounds)))
    return ScriptedChatModel(responses=responses, latency=latency)


def _search_tool(result_chars: int):
    pages = max(1, result_chars // 4000)
    counter = iter(range(10**9))

    @tool
    async def search(query: str) -> str:
        """Search the documents."""
        n = next(counter)
        return w.search_result(n % 40 + 1, pages, result_chars // pages, n)

    return search


async def _one_turn(spec: TurnSpec, settings: Settings) -> tuple[float, dict]:
    model = _turn_model(spec, settings.model_latency_ms / 1000)
    host = make_host(
        model,
        [_search_tool(spec.result_chars)],
        policy=ToolPolicy(trimmable=TRIMMABLE),
    )
    threads = await settings.threads() if settings.threads else MemoryThreadStore()
    graph = create_agent_runtime(threads, host=host)
    prior = (
        w.history(spec.prior_rounds, spec.result_chars, spec.prior_turns)
        if spec.prior_turns
        else []
    )
    state = {"messages": [*prior, HumanMessage(content="What does the lease say?")]}
    config = {"configurable": {"thread_id": f"bench-{time.perf_counter_ns()}"}}
    gc.collect()
    with profile_turn() as profile:
        await graph.ainvoke(state, config)
    summary = profile.summary()
    return summary["wall_ms"], summary


def run_turn(name: str, spec: TurnSpec, settings: Settings, memory: bool) -> Result:
    async def go():
        for _ in range(settings.warmup):
            await _one_turn(spec, settings)
        runs, summaries = [], []
        for _ in range(settings.repeat):
            wall, summary = await _one_turn(spec, settings)
            runs.append(wall)
            summaries.append(summary)
        peak = None
        if memory:
            tracemalloc.start()
            await _one_turn(spec, settings)
            peak = tracemalloc.get_traced_memory()[1] / 1024
            tracemalloc.stop()
        return runs, summaries, peak

    runs, summaries, peak = asyncio.run(go())
    keys = ("model_ms", "tool_ms", "host_ms", "engine_ms", "checkpoint_ms", "unattributed_ms")
    profile = {k: round(statistics.median(s[k] for s in summaries), 3) for k in keys}
    hot = {}
    for s in summaries:
        for seg, data in s["segments"].items():
            if seg.startswith("engine."):
                hot.setdefault(seg, []).append(data["ms"])
    profile.update({f"{seg}_ms": round(statistics.median(v), 3) for seg, v in sorted(hot.items())})
    return Result(name, "turn", runs, profile_ms=profile, peak_kib=peak, rounds=spec.rounds + 1)


def run_all(settings: Settings, only: str | None = None, memory: bool = False) -> dict:
    results = {}
    for name, setup in _micro_cases().items():
        if only and only not in name:
            continue
        results[name] = run_micro(name, setup, settings, memory).stats()
    for name, spec in TURNS.items():
        if only and only not in name:
            continue
        results[name] = run_turn(name, spec, settings, memory).stats()
    return results
