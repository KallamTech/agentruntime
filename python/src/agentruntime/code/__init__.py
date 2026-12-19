"""Code execution: the ``run_code`` tool over a sandbox (SPEC §24).

The tool hands the model's code to a :class:`Sandbox` and returns what it printed.
:class:`~agentruntime.code.wasm.WasmSandbox` is the built-in one (``kallam-agentruntime[code]``): an
interpreter compiled to WebAssembly with no filesystem, network or environment.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence, Union

from langchain_core.tools import tool

from agentruntime.modules import ToolModule

CODE_MODULE = "code"
RUN_CODE_TOOL = "run_code"

LANGUAGES = ("python", "typescript", "javascript")
LANGUAGE_NAMES = {"python": "Python", "typescript": "TypeScript", "javascript": "JavaScript"}

EXITED = "exited"
TIMEOUT = "timeout"
CRASHED = "crashed"

NO_OUTPUT = "(no output; print the values you need)"
TRAILING = "\n\r\t "

RUN_CODE_DESCRIPTION = (
    "Run a short program and get back what it printed. Use it for work that is easier to "
    "compute than to reason out: date arithmetic, interest and totals over many rows, "
    "sorting, counting, parsing or checking structured text.\n\n"
    "The program runs in an isolated sandbox that starts empty every time: no network, no "
    "installed packages, nothing kept from an earlier call, and no files except the ones in "
    "/input, which it can read but not change. Put the data it needs in the code itself, or "
    "read it from /input when the files you need are there, and print every value you want "
    "to see.\n\n"
    "Languages: python (the standard library only; read a file with open('/input/<name>')), "
    "typescript and javascript (the language's built-ins only; no imports, no Node or "
    "browser APIs; input.list(), input.text(name) and input.bytes(name) read /input)."
)

INPUT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
# How much of a refused name the error repeats.
INPUT_NAME_SHOWN = 64


@dataclass(frozen=True)
class CodeLimits:
    seconds: float = 10
    memory_mb: int = 256
    # Each of stdout and stderr; what the program writes past it is dropped.
    output_bytes: int = 65536
    code_chars: int = 100_000
    # The files a run may read under /input: how many, and their size in all.
    input_files: int = 32
    input_bytes: int = 16 << 20


@dataclass(frozen=True)
class CodeResult:
    status: str
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False


DEFAULT_LIMITS = CodeLimits()


# Per run: the files its program may read, by name. Text is sent as UTF-8.
Files = Mapping[str, Union[bytes, str]]
InputFiles = Callable[[dict], Union[Files, None, Awaitable[Union[Files, None]]]]


class Sandbox(Protocol):
    """Runs one program from a clean state, with nothing of the host in its reach."""

    async def run(
        self,
        language: str,
        code: str,
        limits: CodeLimits,
        files: Mapping[str, bytes] | None = None,
    ) -> CodeResult: ...


def format_seconds(seconds: float) -> str:
    return str(int(seconds)) if float(seconds).is_integer() else repr(float(seconds))


def format_result(result: CodeResult, limits: CodeLimits) -> str:
    """The tool's result text for one run."""
    lines = []
    stdout = result.stdout.rstrip(TRAILING)
    if stdout:
        lines.append(stdout)
    stderr = result.stderr.rstrip(TRAILING)
    if stderr:
        lines.append("[stderr]\n" + stderr)
    if result.truncated:
        lines.append(
            f"[output cut: stdout and stderr are limited to {limits.output_bytes} bytes each]"
        )
    if result.status == TIMEOUT:
        lines.append(f"[timed out after {format_seconds(limits.seconds)} s and was stopped]")
    elif result.status == CRASHED:
        lines.append(
            "[crashed: the interpreter stopped. The usual cause is running out of memory "
            f"(limit {limits.memory_mb} MB) or runaway recursion]"
        )
    elif result.exit_code:
        lines.append(f"[exit code {result.exit_code}]")
    return "\n".join(lines) if lines else NO_OUTPUT


def checked(language: str, code: str, limits: CodeLimits, languages: Sequence[str]) -> None:
    """Raises when the call can't run as it is."""
    if language not in languages:
        raise ValueError(f"Unknown language {language}. Use one of: {', '.join(languages)}.")
    if not code.strip():
        raise ValueError("The code is empty.")
    if len(code) > limits.code_chars:
        raise ValueError(f"The code is {len(code)} characters; the limit is {limits.code_chars}.")


def utf8(text: str) -> bytes:
    """UTF-8, a lone surrogate as U+FFFD."""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace").encode("utf-8")


def checked_files(files: Files | None, limits: CodeLimits) -> dict[str, bytes]:
    """The run's input files as bytes of their own, in name order; raises when they can't be given."""
    given: dict[str, bytes] = {}
    size = 0
    for name, data in sorted((files or {}).items()):
        if not isinstance(name, str) or not INPUT_NAME.fullmatch(name):
            raise ValueError(
                f'The input file name "{str(name)[:INPUT_NAME_SHOWN]}" is not allowed: use '
                'letters, digits, ".", "_" and "-".'
            )
        if isinstance(data, str):
            data = utf8(data)
        elif not isinstance(data, (bytes, bytearray, memoryview)):
            raise ValueError(f'The input file "{name}" is neither bytes nor text.')
        size += len(data)
        if size <= limits.input_bytes:
            given[name] = bytes(data)
    if len(files or {}) > limits.input_files:
        raise ValueError(
            f"There are {len(files or {})} input files; the limit is {limits.input_files}."
        )
    if size > limits.input_bytes:
        raise ValueError(
            f"The input files are {size} bytes in all; the limit is {limits.input_bytes}."
        )
    return given


def create_run_code_tool(
    sandbox: Sandbox,
    limits: CodeLimits = DEFAULT_LIMITS,
    languages: Sequence[str] = LANGUAGES,
    files: Callable[[], Any] | None = None,
):
    """``run_code`` over ``sandbox``; ``files()`` gives a run's input files, or awaits them."""

    @tool(RUN_CODE_TOOL, description=RUN_CODE_DESCRIPTION)
    async def run_code(language: str, code: str) -> str:
        checked(language, code, limits, languages)
        given = files() if files is not None else None
        if inspect.isawaitable(given):
            given = await given
        result = await sandbox.run(language, code, limits, checked_files(given, limits))
        return format_result(result, limits)

    return run_code


def run_code_label(args: Any) -> str:
    language = args.get("language") if isinstance(args, dict) else None
    name = LANGUAGE_NAMES.get(language) if isinstance(language, str) else None
    return f"Running {name} code" if name else "Running code"


def code_module(
    sandbox: Sandbox,
    limits: CodeLimits = DEFAULT_LIMITS,
    languages: Sequence[str] = LANGUAGES,
    files: InputFiles | None = None,
) -> ToolModule:
    """The ``code`` module: ``run_code`` over ``sandbox``.

    ``files(configurable)`` gives the files a run's program may read under
    ``/input``; it is asked at each call.
    """
    unknown = [name for name in languages if name not in LANGUAGES]
    if unknown or not languages:
        raise ValueError(f"languages must be among {', '.join(LANGUAGES)}")
    languages = tuple(languages)

    def build(request):
        if files is None:
            return [create_run_code_tool(sandbox, limits, languages)]
        # With input files a program can print what they hold: its output is
        # outside content, and a guard told otherwise would pass it on unmarked.
        guard = getattr(request.host, "guard", None)
        if RUN_CODE_TOOL in (getattr(guard, "content_free", None) or ()):
            raise ValueError(
                "run_code is given input files, so its output may carry what they hold: "
                "take run_code out of the guard's content_free."
            )
        return [
            create_run_code_tool(sandbox, limits, languages, lambda: files(request.configurable))
        ]

    return ToolModule(name=CODE_MODULE, build=build, labels={RUN_CODE_TOOL: run_code_label})


__all__ = [
    "CODE_MODULE",
    "CRASHED",
    "EXITED",
    "LANGUAGES",
    "NO_OUTPUT",
    "RUN_CODE_DESCRIPTION",
    "RUN_CODE_TOOL",
    "TIMEOUT",
    "CodeLimits",
    "CodeResult",
    "Files",
    "InputFiles",
    "Sandbox",
    "checked",
    "checked_files",
    "code_module",
    "create_run_code_tool",
    "format_result",
    "format_seconds",
    "run_code_label",
    "utf8",
]
