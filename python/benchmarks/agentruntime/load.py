"""Many chats at once on one process, against a local Postgres.

    PYTHONPATH=. uv run --all-extras python -m benchmarks.agentruntime.load \\
        --dsn postgresql://postgres:postgres@127.0.0.1:54322/postgres --chats 50

Each chat runs ``--turns`` turns, a user's pause apart; each turn makes
``--rounds`` tool rounds and an answer, with the model and the tools taking
their (jittered) latencies. The thread, result and run-record stores are the
Postgres ones, on one pool of ``--pool`` connections, as in a pod. Reported:
how long turns take against the time they spend waiting on the model and
tools, the database queries per turn by kind, how long queries waited for a
connection, event-loop lag, and peak memory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import resource
import statistics
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits, ToolPolicy
from agentruntime.testing import ScriptedChatModel, make_host
from benchmarks.agentruntime import workloads as w

QUERY_KINDS = (
    "load",
    "save",
    "save_progress",
    "run_of",
    "claim",
    "end",
    "take",
    "peek_inbox",
    "drop_from_inbox",
    "enqueue",
    "set_digest",
    "digests",
    "get",
)


class _CountingPool:
    """The pool, counting each connection checkout and how long it waited for one.

    ``rtt`` holds each checked-out connection that much longer, standing in for
    the network round trip to a remote database (a local one answers in <1 ms).
    """

    def __init__(self, pool, rtt: float = 0.0):
        self._pool = pool
        self._rtt = rtt
        self.checkouts = 0
        self.waits: list[float] = []

    @asynccontextmanager
    async def connection(self, *args, **kwargs):
        started = time.perf_counter()
        async with self._pool.connection(*args, **kwargs) as conn:
            self.waits.append(time.perf_counter() - started)
            self.checkouts += 1
            if self._rtt:
                await asyncio.sleep(self._rtt)
            yield conn


def _count(store, counter: Counter, prefix: str):
    for kind in QUERY_KINDS:
        method = getattr(store, kind, None)
        if method is None:
            continue

        async def counted(*args, _method=method, _kind=f"{prefix}.{kind}", **kwargs):
            counter[_kind] += 1
            return await _method(*args, **kwargs)

        setattr(store, kind, counted)
    return store


class _Model(ScriptedChatModel):
    """Calls ``search`` for ``rounds`` rounds, then answers; a fresh script every turn."""

    rounds: int = 3
    jitter: float = 0.3
    turn: int = 0

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        since_question = 0
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, AIMessage):
                since_question += 1
        if since_question < self.rounds:
            reply = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search",
                        "args": {"query": f"q{since_question}"},
                        "id": f"t{self.turn}r{since_question}-{random.random():.6f}",
                    }
                ],
            )
        else:
            reply = AIMessage(content=w.cited_answer(8, seed=self.turn))
        self.responses.append(reply)
        await asyncio.sleep(self.latency * random.uniform(1 - self.jitter, 1 + self.jitter))
        return self._generate(messages, stop, run_manager, **kwargs)


def _search(latency: float, result_chars: int):
    @tool
    async def search(query: str) -> str:
        """Search the documents."""
        await asyncio.sleep(latency * random.uniform(0.7, 1.3))
        return w.search_result(random.randint(1, 40), 2, result_chars // 2, random.randint(0, 999))

    return search


class _Digester:
    async def digest(self, tool, args, content, question):
        await asyncio.sleep(0.4)
        return "A short digest of the result."


async def _chat(index: int, args, pool, stores, samples: list, counter: Counter) -> None:
    from agentruntime.results import PostgresResultStore
    from agentruntime.threads import PostgresThreadStore

    await asyncio.sleep(random.uniform(0, args.ramp))
    model = _Model(responses=[], latency=args.model_latency, rounds=args.rounds)
    host = make_host(
        model,
        [_search(args.tool_latency, args.result_chars)],
        policy=ToolPolicy(trimmable=frozenset({"search"})),
        digester=_Digester(),
        limits=EngineLimits(tool_stall_seconds=None),
    )
    threads = _count(PostgresThreadStore(pool), counter, "threads")
    results = _count(PostgresResultStore(pool), counter, "results")
    stores.append(threads)
    runtime = create_agent_runtime(threads, host=host, results=results)
    thread = f"load-{args.tag}-{index}"
    for turn in range(args.turns):
        model.turn = turn
        config = {"configurable": {"thread_id": thread, "run_id": f"{thread}-t{turn}"}}
        started = time.perf_counter()
        await runtime.ainvoke({"messages": [HumanMessage(content=f"Question {turn}")]}, config)
        samples.append(time.perf_counter() - started)
        await asyncio.sleep(random.uniform(0.5, 1.5) * args.think)
    await threads.delete(thread)


async def _loop_lag(stop: asyncio.Event, lags: list) -> None:
    while not stop.is_set():
        started = time.perf_counter()
        await asyncio.sleep(0.05)
        lags.append(time.perf_counter() - started - 0.05)


async def run(args) -> dict:
    from psycopg_pool import AsyncConnectionPool

    from agentruntime.results import PostgresResultStore
    from agentruntime.threads import PostgresThreadStore

    random.seed(args.seed)
    async with AsyncConnectionPool(
        args.dsn,
        kwargs={"autocommit": True, "prepare_threshold": None},
        min_size=args.pool,
        max_size=args.pool,
        open=False,
    ) as raw:
        await PostgresThreadStore(raw).setup()
        await PostgresResultStore(raw).setup()
        pool = _CountingPool(raw, args.db_rtt_ms / 1000)
        samples: list[float] = []
        counter: Counter = Counter()
        lags: list[float] = []
        stop = asyncio.Event()
        lag_task = asyncio.create_task(_loop_lag(stop, lags))
        started = time.perf_counter()
        await asyncio.gather(
            *(_chat(i, args, pool, [], samples, counter) for i in range(args.chats))
        )
        elapsed = time.perf_counter() - started
        stop.set()
        await lag_task
        stats = raw.get_stats()

    turns = len(samples)
    ideal = (args.rounds + 1) * args.model_latency + args.rounds * args.tool_latency
    waits = sorted(pool.waits)
    return {
        "chats": args.chats,
        "turns": turns,
        "pool": args.pool,
        "db_rtt_ms": args.db_rtt_ms,
        "elapsed_s": round(elapsed, 1),
        "turn_s": {
            "ideal": round(ideal, 2),
            "p50": round(statistics.median(samples), 2),
            "p95": round(sorted(samples)[int(turns * 0.95) - 1], 2),
            "max": round(max(samples), 2),
        },
        "queries_per_turn": round(pool.checkouts / turns, 1),
        "queries_by_kind_per_turn": {k: round(v / turns, 1) for k, v in sorted(counter.items())},
        "queries_per_s": round(pool.checkouts / elapsed, 1),
        "connection_wait_ms": {
            "p50": round(waits[len(waits) // 2] * 1000, 2),
            "p95": round(waits[int(len(waits) * 0.95)] * 1000, 2),
            "max": round(waits[-1] * 1000, 1),
            "total_s": round(sum(waits), 1),
        },
        "pool_stats": {
            k: stats.get(k)
            for k in ("requests_num", "requests_waiting", "requests_wait_ms", "usage_ms")
        },
        "loop_lag_ms": {
            "p95": round(sorted(lags)[int(len(lags) * 0.95)] * 1000, 1),
            "max": round(max(lags) * 1000, 1),
        },
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--chats", type=int, default=50)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--pool", type=int, default=4)
    parser.add_argument("--model-latency", type=float, default=2.0)
    parser.add_argument("--tool-latency", type=float, default=1.0)
    parser.add_argument("--result-chars", type=int, default=6000)
    parser.add_argument("--ramp", type=float, default=10.0, help="chats start within this many s")
    parser.add_argument("--think", type=float, default=5.0, help="s between a chat's turns")
    parser.add_argument(
        "--db-rtt-ms", type=float, default=0.0, help="round trip per query to a remote database"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default=str(int(time.time())))
    args = parser.parse_args(argv)
    host = args.dsn.split("@")[-1].split("/")[0]
    if not host.startswith(("localhost", "127.0.0.1")):
        sys.exit(f"refusing to load-test a non-local database ({host})")
    print(json.dumps(asyncio.run(run(args)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
