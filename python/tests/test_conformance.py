"""The engine against its conformance cases (``agentruntime/conformance``)."""

import asyncio
import inspect

import pytest

from agentruntime import conformance
from agentruntime.conformance import load_cases, run_case
from agentruntime.threads import MemoryThreadStore

CASES = load_cases()
ACTING = [(p, c) for p, c in CASES if any(step.get("when") for step in c.get("steps") or [])]


@pytest.mark.parametrize("case", [c for _, c in CASES], ids=[p.stem for p, _ in CASES])
async def test_case(case):
    assert await run_case(case) == case["expect"]


def slow_store(slowed: tuple[str, ...] | None) -> type[MemoryThreadStore]:
    """A store whose calls (all of them, or the ones named) take a moment, as a database's do."""

    class SlowStore(MemoryThreadStore):
        def __getattribute__(self, name):
            value = super().__getattribute__(name)
            if name.startswith("_") or not inspect.iscoroutinefunction(value):
                return value
            if slowed is not None and name not in slowed:
                return value

            async def slow(*args, **kwargs):
                await asyncio.sleep(0.001)
                return await value(*args, **kwargs)

            return slow

    return SlowStore


def test_some_cases_take_actions():
    assert len(ACTING) >= 9


# What an action calls (a send reads the run, then adds to the inbox), and everything.
@pytest.mark.parametrize(
    "slowed", [("run_of", "enqueue", "request_stop"), None], ids=["action", "all"]
)
@pytest.mark.parametrize("case", [c for _, c in ACTING], ids=[p.stem for p, _ in ACTING])
async def test_a_case_with_actions_gives_the_same_result_on_a_slow_store(case, slowed, monkeypatch):
    # An action is taken from outside the run. A case must hold the run until it has landed, or
    # it passes on a store that answers at once and fails now and then on a database.
    monkeypatch.setattr(conformance, "MemoryThreadStore", slow_store(slowed))
    assert await run_case(case) == case["expect"]
