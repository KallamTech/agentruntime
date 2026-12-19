"""``python -m agentruntime.code fetch|check``: get the sandbox's interpreters, or try them."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from agentruntime.code import LANGUAGES, CodeLimits, format_result
from agentruntime.code.artifacts import ArtifactError, default_dir, fetch

HELLO = {
    "python": "print(6 * 7)",
    "javascript": "console.log(6 * 7)",
    "typescript": "const answer: number = 6 * 7;\nconsole.log(answer)",
}


async def check(directory: Path) -> bool:
    from agentruntime.code.wasm import WasmSandbox

    sandbox = WasmSandbox(directory)
    limits = CodeLimits()
    passed = True
    for language in LANGUAGES:
        text = format_result(await sandbox.run(language, HELLO[language], limits), limits)
        print(f"{language}: {'ok' if text == '42' else text}")
        passed = passed and text == "42"
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agentruntime.code")
    parser.add_argument("command", choices=["fetch", "check"])
    parser.add_argument("--dir", type=Path, default=None, help="default: AGENTRUNTIME_CODE_DIR")
    args = parser.parse_args(argv)
    directory = args.dir or default_dir()
    try:
        if args.command == "fetch":
            for path in fetch(directory):
                print(path)
            return 0
        return 0 if asyncio.run(check(directory)) else 1
    except ArtifactError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
