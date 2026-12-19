"""Context size and prompt-cache cost of long conversations, per context policy.

    uv run python -m benchmarks.agentruntime.context_scale
    uv run python -m benchmarks.agentruntime.context_scale --scenarios days5x6 --json out.json

No model or database: the real engine runs with a scripted model over a
generated case (``scale_sim.py``), and each call is priced
with a prompt-cache model. Tool schemas (12k) and the system prompt (10k) are
in every call. Answer quality is out of scope here.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

from benchmarks.agentruntime.scale_sim import (
    HOURS,
    POLICIES,
    compare,
    daily,
    marathon,
    research,
)

SCENARIOS = {
    "warm30": ("30 turns, 2 min apart, 6-page searches", lambda: research(30, recall_every=5)),
    "heavy30": (
        "30 turns, 2 min apart, 14-page searches",
        lambda: research(30, hits=14, recall_every=5),
    ),
    "days5x6": ("5 days of 6 turns, cache gone overnight", lambda: daily(5, 6)),
    "pauses20": ("20 turns, 10 min apart", lambda: research(20, gap=600)),
    "long60": ("60 turns, 2 min apart, 10-page searches", lambda: research(60, hits=10)),
    "days4x15": (
        "4 days of 15 turns, 10-page searches, cache gone overnight",
        lambda: daily(4, 15, hits=10),
    ),
    "marathon40": ("one turn, 40 search/read rounds", lambda: marathon(40)),
    "switch": (
        "16 turns, Claude from turn 8 on",
        lambda: research(16, models={t: "large-5min" for t in range(8, 16)}),
    ),
    "weekly": (
        "4 sessions a week apart, 8 turns each",
        lambda: research(32, gaps={t: 7 * 24 * HOURS for t in (8, 16, 24)}),
    ),
}
MODELS = ("large", "large-5min")


def _row(name, run, base) -> str:
    calls = len(run.calls)
    delta = "—" if run is base else f"{run.cost / base.cost - 1:+.0%}"
    return (
        f"| {name} | {calls} | {run.peak:,} | {run.total_input // calls:,} | {run.final_tokens:,} "
        f"| {run.total_input:,} | {run.total_uncached:,} | {run.cost:.2f} | {delta} "
        f"| {len(run.compactions)} | {run.evicted} |"
        + (f" recalls {sum(run.recalls.values())}/{len(run.recalls)} exact" if run.recalls else "")
    )


async def main(scenarios, policies, models, out) -> None:
    logging.disable(logging.WARNING)
    dump = {}
    for key in scenarios:
        title, build = SCENARIOS[key]
        for model in models:
            started = time.time()
            runs = await compare(build(), policies, model=model)
            base = runs.get("baseline") or next(iter(runs.values()))
            print(f"\n### {key} ({title}), {model}\n")
            print(
                "| policy | calls | peak | mean/call | history at end | input | uncached | $ "
                "| vs baseline | compactions | evicted |"
            )
            print("|---|---|---|---|---|---|---|---|---|---|---|")
            for name, run in runs.items():
                print(_row(name, run, base))
            print(f"\n({time.time() - started:.1f}s)")
            dump[f"{key}:{model}"] = {
                name: {
                    "calls": [vars(c) for c in run.calls],
                    "compactions": run.compactions,
                    "evicted": run.evicted_by_turn,
                    "recalls": run.recalls,
                    "cost": run.cost,
                }
                for name, run in runs.items()
            }
    if out:
        Path(out).write_text(json.dumps(dump))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--policies", default=",".join(POLICIES))
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--json", help="write every call's numbers here")
    args = parser.parse_args()
    asyncio.run(
        main(
            [s for s in args.scenarios.split(",") if s],
            [p for p in args.policies.split(",") if p],
            [m for m in args.models.split(",") if m],
            args.json,
        )
    )
