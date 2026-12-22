"""Database queries per turn under concurrent chats (``benchmarks/agentruntime/load.py``).

The pool is the bottleneck of a busy pod, so the count per turn is a budget:
raise it only knowingly.
"""

import argparse
import os

import pytest

from benchmarks.agentruntime.load import run

DSN = os.getenv("AGENTRUNTIME_TEST_DSN")
# Four tool rounds and an answer: claim, load, end, a first record read, one inbox
# read, eleven saves, four result saves, four digests and one digest read.
QUERY_BUDGET_PER_TURN = 25


@pytest.mark.skipif(not DSN, reason="set AGENTRUNTIME_TEST_DSN to a local Postgres")
async def test_concurrent_chats_stay_within_the_query_budget():
    args = argparse.Namespace(
        dsn=DSN,
        chats=10,
        turns=2,
        rounds=4,
        pool=4,
        model_latency=0.05,
        tool_latency=0.02,
        result_chars=6000,
        ramp=0.2,
        think=0.05,
        seed=3,
        db_rtt_ms=0.0,
        tag=f"t{os.getpid()}",
    )
    report = await run(args)

    assert report["turns"] == 20
    assert report["queries_per_turn"] <= QUERY_BUDGET_PER_TURN, report["queries_by_kind_per_turn"]
    assert report["queries_by_kind_per_turn"]["threads.peek_inbox"] <= 1.5
