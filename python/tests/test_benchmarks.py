"""The benchmark suite keeps running, and its regression check flags real slowdowns."""

from benchmarks.agentruntime.__main__ import compare
from benchmarks.agentruntime.bench import TURNS, Settings, _micro_cases, run_micro, run_turn


def test_every_micro_case_runs():
    for name, setup in _micro_cases().items():
        stats = run_micro(name, setup, Settings(repeat=1, warmup=0), memory=False).stats()
        assert stats["median_ms"] >= 0, name


def test_a_turn_case_reports_its_breakdown():
    stats = run_turn(
        "turn.10_tool_rounds",
        TURNS["turn.10_tool_rounds"],
        Settings(repeat=1, warmup=0),
        memory=True,
    ).stats()

    profile = stats["profile_median_ms"]
    assert {"model_ms", "tool_ms", "host_ms", "engine_ms", "unattributed_ms"} <= set(profile)
    assert stats["engine_ms_per_model_call"] > 0
    assert stats["peak_kib"] > 0


def test_compare_flags_only_meaningful_slowdowns():
    baseline = {
        "results": {"a": {"median_ms": 10.0}, "b": {"median_ms": 0.1}, "c": {"median_ms": 5.0}}
    }
    current = {
        "results": {
            "a": {"median_ms": 14.0},
            "b": {"median_ms": 0.25},
            "c": {"median_ms": 5.5},
            "d": {"median_ms": 1},
        }
    }

    assert compare(current, baseline, tolerance=0.25, floor_ms=0.2) == [
        "a: 10.000 -> 14.000 ms (+40%)"
    ]
