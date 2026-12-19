"""``python -m agentruntime.conformance [--record] [--cases DIR] [names…]``: check or rewrite the cases."""

import asyncio
import json
import sys
from pathlib import Path

from agentruntime.conformance import load_cases, run_case


async def main(args: list[str]) -> int:
    record = "--record" in args
    cases = None
    if "--cases" in args:
        at = args.index("--cases")
        cases = Path(args[at + 1])
        args = args[:at] + args[at + 2 :]
    names = {a for a in args if not a.startswith("--")}
    failed = 0
    for path, case in load_cases(cases):
        if names and path.stem not in names:
            continue
        observed = await run_case(case)
        if record:
            path.write_text(
                json.dumps({**case, "expect": observed}, indent=2, ensure_ascii=False) + "\n"
            )
            print(f"recorded {path.stem}")
        elif observed != case.get("expect"):
            failed += 1
            print(f"FAIL {path.stem}")
        else:
            print(f"ok   {path.stem}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
