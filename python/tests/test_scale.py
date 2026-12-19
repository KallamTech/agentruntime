"""Long conversations: context size, prompt-cache reuse and cost as chats grow.

Driven through the real engine by ``scale_sim`` (scripted model, generated
case, simulated provider cache). ``scripts/simulate_context_scale.py`` prints
the same at full size.
"""

import dataclasses

import pytest

from agentruntime.host import EngineLimits
from benchmarks.agentruntime.scale_sim import (
    POLICIES,
    Policy,
    PromptCache,
    compare,
    daily,
    marathon,
    research,
    simulate,
)

_runs: dict = {}


async def _compare(key, build, policies):
    if key not in _runs:
        _runs[key] = await compare(build(), policies)
    return _runs[key]


async def _warm():
    return await _compare(
        "warm", lambda: research(16, recall_every=5), ("baseline", "window1", "window2")
    )


def test_the_cache_model_matches_the_provider_rule():
    cache = PromptCache(ttls={"a": 300, "b": 300}, schema_tokens=1_000, minimum=1_024, block=128)
    tokens = [500, 400, 300, 200]

    assert cache.read("a", ["s", "u1", "x"], tokens[:3], at=0) == 0
    # Same instructions, the input differs at the end: only the system block.
    assert cache.read("a", ["s", "u1", "y"], tokens[:3], at=10) == 1_408  # 1,500 to a block
    # The whole earlier input is a prefix: all of it.
    assert cache.read("a", ["s", "u1", "y", "z"], tokens, at=20) == 2_176  # 2,200
    assert cache.read("b", ["s", "u1", "y", "z"], tokens, at=21) == 0
    # Other instructions: nothing.
    assert cache.read("a", ["s2", "u1", "y", "z"], tokens, at=22) == 0
    assert cache.read("a", ["s", "u1", "y", "z"], tokens, at=1_000) == 0
    small = PromptCache(ttls={"a": 300}, schema_tokens=0, minimum=1_024)
    small.read("a", ["s"], [800], at=0)
    assert small.read("a", ["s"], [800], at=1) == 0


async def test_the_context_per_call_stops_growing_with_the_results_of_earlier_turns():
    runs = await _warm()

    def growth(run):
        return run.turn_calls(15)[0].tokens - run.turn_calls(3)[0].tokens

    # Twelve turns of 6-page searches: the baseline carries them all, the window a
    # reference for each.
    assert growth(runs["window1"]) < 0.4 * growth(runs["baseline"])
    assert runs["window1"].peak < 0.75 * runs["baseline"].peak


async def test_warm_turns_reuse_the_cache_and_a_reference_rewrite_rereads_a_short_tail():
    runs = await _warm()
    window = runs["window1"]

    starts = [window.turn_calls(t)[0] for t in range(1, 16)]
    assert all(call.uncached < 3_000 for call in starts)
    for policy in ("baseline", "window1"):
        assert all(c.cached >= 0.7 * c.tokens for c in runs[policy].calls[1:]), policy
    assert window.total_uncached < runs["baseline"].total_uncached


async def test_a_one_turn_window_is_the_cheapest_policy_on_a_long_warm_chat():
    runs = await _warm()

    assert runs["window1"].cost < runs["baseline"].cost
    # Two turns back, the newest earlier request that is still a prefix is two
    # turns old, so each rewrite re-reads two turns.
    assert runs["window1"].cost < runs["window2"].cost


async def test_recalls_deep_in_a_long_chat_return_the_original_text():
    runs = await _warm()

    assert len(runs["window1"].recalls) == 3
    assert all(runs["window1"].recalls.values())


async def test_a_cold_return_rereads_far_less_than_the_baseline():
    runs = await _compare("days", lambda: daily(3, 6), ("baseline", "window1"))

    # Schemas and system prompt, re-read by both; the first call has little else.
    fixed = runs["baseline"].calls[0].tokens
    for turn in (6, 12):
        window, baseline = runs["window1"].turn_calls(turn)[0], runs["baseline"].turn_calls(turn)[0]
        assert window.cached == baseline.cached == 0
        assert window.uncached - fixed < 0.5 * (baseline.uncached - fixed)


async def test_a_cold_return_to_a_long_history_folds_it_and_reads_less():
    small = EngineLimits(rest_compact_tokens=8_000, rest_keep_tokens=4_000)
    folded = await simulate(daily(2, 12, hits=10), Policy("fold", limits=small))
    kept = await simulate(daily(2, 12, hits=10), Policy("nofold", limits=EngineLimits()))

    assert len(folded.compactions) == 1 and not kept.compactions
    assert folded.turn_calls(12)[0].tokens < kept.turn_calls(12)[0].tokens
    assert folded.final_tokens < kept.final_tokens


async def test_a_model_switch_is_cold_for_the_new_model():
    claude_from_4 = {t: "large-5min" for t in range(4, 8)}
    switched = await simulate(research(8, models=claude_from_4), POLICIES["window2"])
    same = await simulate(research(8), POLICIES["window2"])

    assert switched.turn_calls(4)[0].cached == 0
    assert switched.turn_calls(4)[0].model == "large-5min"
    # The two-turn window shrinks to one on the switch, as on any cold turn.
    assert switched.evicted_by_turn[4] > same.evicted_by_turn[4]
    assert switched.turn_calls(5)[0].cached > 0


async def test_references_keep_a_long_chat_under_the_compaction_threshold():
    limits = EngineLimits(compact_threshold_tokens=60_000, keep_tokens=30_000)
    baseline = await simulate(research(16), Policy("baseline", results=False, limits=limits))
    window = await simulate(
        research(16),
        Policy("window1", limits=dataclasses.replace(limits, result_window_turns=1)),
    )

    assert len(baseline.compactions) >= 2
    assert not window.compactions


async def test_one_long_turn_is_bounded_by_view_trimming_not_by_the_window():
    runs = await compare(marathon(16), ("baseline", "window1"))

    assert runs["window1"].peak < runs["window1"].final_tokens
    assert [c.tokens for c in runs["window1"].calls] == [c.tokens for c in runs["baseline"].calls]
    assert not runs["window1"].evicted


@pytest.fixture(autouse=True, scope="module")
def _quiet():
    import logging

    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)
