"""Run the engine benchmarks: ``uv run python -m benchmarks.agentruntime --help``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.agentruntime.bench import Settings, run_all

HERE = Path(__file__).resolve().parent


def _machine() -> dict:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        sha = ""
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "git": sha,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _postgres(dsn: str):
    host = dsn.split("@")[-1].split("/")[0]
    if not host.startswith(("localhost", "127.0.0.1")):
        sys.exit(f"refusing to benchmark against a non-local database ({host})")

    from psycopg_pool import AsyncConnectionPool

    from agentruntime.threads import PostgresThreadStore

    pools: dict = {}

    async def make():
        # One pool per event loop: each benchmark case runs in its own loop.
        loop = asyncio.get_running_loop()
        if loop not in pools:
            pool = AsyncConnectionPool(dsn, kwargs={"autocommit": True}, open=False)
            await pool.open()
            await PostgresThreadStore(pool).setup()
            pools[loop] = pool
        return PostgresThreadStore(pools[loop])

    return make


def compare(current: dict, baseline: dict, tolerance: float, floor_ms: float) -> list[str]:
    """Cases whose median got slower than the baseline by more than ``tolerance``."""
    slower = []
    for name, now in current["results"].items():
        before = baseline["results"].get(name)
        if not before:
            continue
        a, b = before["median_ms"], now["median_ms"]
        if b > a * (1 + tolerance) and b - a > floor_ms:
            slower.append(f"{name}: {a:.3f} -> {b:.3f} ms (+{(b / a - 1) * 100:.0f}%)")
    return slower


def _table(results: dict) -> str:
    lines = [f"{'case':40} {'median':>10} {'p95':>10}  breakdown (median ms)"]
    for name, r in results.items():
        extra = ""
        if "profile_median_ms" in r:
            p = r["profile_median_ms"]
            extra = (
                f"engine {p['engine_ms']:.1f} | runtime {p['unattributed_ms']:.1f}"
                f" | checkpoint {p['checkpoint_ms']:.1f} | host {p['host_ms']:.1f}"
                f" | model {p['model_ms']:.1f} | tool {p['tool_ms']:.1f}"
                f" | per model call: engine {r['engine_ms_per_model_call']:.2f}"
                f" checkpoint {r['checkpoint_ms_per_model_call']:.2f}"
            )
        if "peak_kib" in r:
            extra += f" | peak {r['peak_kib'] / 1024:.1f} MiB"
        lines.append(f"{name:40} {r['median_ms']:>10.3f} {r['p95_ms']:>10.3f}  {extra}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.agentruntime")
    parser.add_argument("--only", help="run cases whose name contains this")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="repeat 3, warmup 1")
    parser.add_argument("--model-latency-ms", type=float, default=0.0)
    parser.add_argument("--memory", action="store_true", help="also record peak memory")
    parser.add_argument("--postgres", metavar="DSN", help="checkpoint to a local Postgres")
    parser.add_argument("--save", type=Path, help="write results JSON here")
    parser.add_argument("--compare", type=Path, help="baseline JSON to compare against")
    parser.add_argument("--tolerance", type=float, default=0.25)
    parser.add_argument("--floor-ms", type=float, default=0.2)
    args = parser.parse_args(argv)
    logging.getLogger("agentruntime").setLevel(logging.ERROR)

    settings = Settings(
        repeat=3 if args.quick else args.repeat,
        warmup=1 if args.quick else args.warmup,
        model_latency_ms=args.model_latency_ms,
        threads=_postgres(args.postgres) if args.postgres else None,
    )
    report = {
        "machine": _machine(),
        "settings": {
            "repeat": settings.repeat,
            "model_latency_ms": settings.model_latency_ms,
            "threads": "postgres" if args.postgres else "memory",
        },
        "results": run_all(settings, only=args.only, memory=args.memory),
    }
    print(_table(report["results"]))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nsaved {args.save}")
    if args.compare:
        baseline = json.loads(args.compare.read_text())
        if baseline["machine"].get("machine") != report["machine"]["machine"]:
            print("\nwarning: baseline was recorded on a different machine")
        slower = compare(report, baseline, args.tolerance, args.floor_ms)
        if slower:
            print("\nslower than baseline:\n  " + "\n  ".join(slower))
            return 1
        print("\nno case slower than baseline beyond tolerance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
