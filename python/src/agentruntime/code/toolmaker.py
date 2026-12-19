"""The toolmaker: the agent's own tools and capabilities, kept with its owner's approval (SPEC §30).

A made tool is a program run in the same sandbox as ``run_code``, so it reaches nothing either.
A made capability is a guide the agent wrote, served by ``load_guidance``.
"""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Iterable, Mapping, Protocol, Sequence, Union

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agentruntime.code import (
    DEFAULT_LIMITS,
    EXITED,
    LANGUAGES,
    CodeLimits,
    Sandbox,
    checked,
    format_result,
    utf8,
)
from agentruntime.guidance import GUIDANCE_TOOL, Guide, create_guidance_tool
from agentruntime.host import ToolPolicy, ToolRequest
from agentruntime.modules import ToolModule
from agentruntime.runtime import forget_toolsets, interrupt

TOOLMAKER_MODULE = "toolmaker"
MAKE_TOOL = "make_tool"
MAKE_CAPABILITY = "make_capability"
INPUT_FILE = "input.json"

NAME = re.compile(r"[a-z][a-z0-9_]{2,39}")
MAX_DESCRIPTION = 500
MAX_INSTRUCTIONS = 4000
MAX_USES = 12
# The first number JavaScript writes with an exponent.
JS_EXPONENT = 1e21
ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")

MAKE_TOOL_DESCRIPTION = (
    "Make a new tool for yourself from a short program, when a job needs the same computation "
    "again and again, or the owner asks for a tool. The program gets the call's input as a JSON "
    f"object in the file {INPUT_FILE} (javascript or typescript: "
    f"JSON.parse(input.text('{INPUT_FILE}')); python: json.load(open('/input/{INPUT_FILE}'))) "
    "and prints its result. It runs in the same sandbox as run_code: no network, no files but "
    "its input, nothing kept between calls.\n\n"
    "Give `example`, a JSON object to try it on: the tool is kept only when that trial ends "
    "normally, and the owner approves it after seeing the program and what the trial printed. "
    "Once kept, call it by its name with `input`, a JSON object. Making a tool with the name of "
    "one you made before replaces it."
)

MAKE_CAPABILITY_DESCRIPTION = (
    "Make a capability: a kind of work you have learned to do, kept so you do it the same good "
    "way every time. Write `instructions`, the steps that work (which tools to call, in what "
    "order, what to check), and list in `tools` the tools they use: tools you have now, your "
    "own made tools included. Make one when the owner asks, or after a job you will clearly be "
    "asked to do again. The owner approves it before it is kept; from then on it is one of your "
    f"guides, loaded with {GUIDANCE_TOOL} when a job matches its description. Making one with "
    "the name of one you made before replaces it."
)

MADE_NOTE = f"(A tool you made with {MAKE_TOOL}. Give its input as a JSON object.)"


@dataclass(frozen=True)
class MadeTool:
    """A tool the agent made: its program and what it is for."""

    name: str
    description: str
    language: str
    code: str


@dataclass(frozen=True)
class MadeCapability:
    """A kind of work the agent learned to do: when it applies, how, and the tools it uses."""

    name: str
    description: str
    instructions: str
    tools: list[str] = field(default_factory=list)


class ToolShelf(Protocol):
    """Where the host keeps an agent's made tools: they outlive the run that made them."""

    def list(self, configurable: dict) -> Sequence[MadeTool] | Awaitable[Sequence[MadeTool]]: ...

    def save(self, configurable: dict, made: MadeTool) -> None | Awaitable[None]: ...


class CapabilityShelf(Protocol):
    def list(
        self, configurable: dict
    ) -> Sequence[MadeCapability] | Awaitable[Sequence[MadeCapability]]: ...

    def save(self, configurable: dict, made: MadeCapability) -> None | Awaitable[None]: ...


async def _settled(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _reject_constant(name: str) -> Any:
    raise ValueError(name)


def _as_javascript(value: Any) -> Any:
    """``value`` as JavaScript's JSON.parse holds it, so both engines write the same JSON."""
    if isinstance(value, float) and value.is_integer() and abs(value) < JS_EXPONENT:
        return int(value)
    if isinstance(value, list):
        return [_as_javascript(v) for v in value]
    if isinstance(value, dict):
        indexes = sorted(
            (k for k in value if ARRAY_INDEX.fullmatch(k) and int(k) < 2**32 - 1), key=int
        )
        keys = [*indexes, *(k for k in value if k not in indexes)]
        return {k: _as_javascript(value[k]) for k in keys}
    return value


def input_of(given: Union[str, Mapping[str, Any]]) -> str:
    """The input as the program reads it: a JSON object, written compactly."""
    value: Any = given
    if isinstance(given, str):
        try:
            value = json.loads(given, parse_constant=_reject_constant)
        except ValueError:
            raise ValueError("The input must be a JSON object.") from None
    if not isinstance(value, dict):
        raise ValueError("The input must be a JSON object.")
    return json.dumps(_as_javascript(value), ensure_ascii=False, separators=(",", ":"))


async def _run(sandbox: Sandbox, made: MadeTool, given: str, limits: CodeLimits):
    return await sandbox.run(made.language, made.code, limits, {INPUT_FILE: utf8(given)})


def kept(reply: Any) -> tuple[bool, str]:
    """Whether the owner's reply keeps it (``{"accepted": True}`` or ``True``), and their notes."""
    if reply is True:
        return True, ""
    if isinstance(reply, dict):
        notes = reply.get("notes")
        return reply.get("accepted") is True, notes.strip() if isinstance(notes, str) else ""
    return False, reply.strip() if isinstance(reply, str) else ""


def _declined(notes: str) -> str:
    return f"Not kept. The owner said: {notes}" if notes else "Not kept: the owner declined."


def _checked_name(name: str) -> str:
    name = name.strip()
    if not NAME.fullmatch(name):
        raise ValueError(
            f'The name "{name[:40]}" is not allowed: use 3 to 40 lowercase letters, digits and '
            '"_", starting with a letter.'
        )
    return name


JsonObject = Union[str, dict[str, Any]]


class _InputArgs(BaseModel):
    input: JsonObject = Field(description="The input, a JSON object")


def made_tool(sandbox: Sandbox, made: MadeTool, limits: CodeLimits) -> StructuredTool:
    async def call(input: JsonObject) -> str:
        return format_result(await _run(sandbox, made, input_of(input), limits), limits)

    return StructuredTool.from_function(
        coroutine=call,
        name=made.name,
        description=f"{made.description}\n\n{MADE_NOTE}",
        args_schema=_InputArgs,
    )


def capability_guide(made: MadeCapability) -> Guide:
    """The guide a made capability is loaded as."""
    uses = f"\n\nTools this uses: {', '.join(made.tools)}." if made.tools else ""
    return Guide(made.description, f"{made.instructions}{uses}")


def _label(prefix: str):
    def label(args: Any) -> str:
        name = args.get("name") if isinstance(args, dict) else None
        return f"{prefix}{'' if name is None else name}"

    return label


def _guide_label(args: Any) -> str:
    name = args.get("name") if isinstance(args, dict) else None
    return f"Following {'a guide' if name is None else name}"


def toolmaker_module(
    sandbox: Sandbox,
    shelf: ToolShelf,
    *,
    making: bool = True,
    capabilities: CapabilityShelf | None = None,
    guides: Mapping[str, Guide] | None = None,
    max_capabilities: int = 20,
    limits: CodeLimits = DEFAULT_LIMITS,
    languages: Sequence[str] = LANGUAGES,
    approve: bool = True,
    reserved: Iterable[str] = (),
    max_tools: int = 20,
) -> ToolModule:
    """The ``toolmaker`` module: ``make_tool`` and every tool the agent made, kept on ``shelf``.

    With ``capabilities``, also ``make_capability`` and ``load_guidance`` over the host's
    ``guides`` and the capabilities made there. ``making=False`` offers only what is on the
    shelves. ``reserved`` are the host's other tools: a made tool may not take their names, and
    a capability may use them.
    """
    languages = tuple(languages)
    host_tools = tuple(reserved)
    host_guides = dict(guides or {})
    taken = {MAKE_TOOL, *host_tools}
    if capabilities is not None:
        taken |= {MAKE_CAPABILITY, GUIDANCE_TOOL}

    def make(configurable: dict) -> StructuredTool:
        class _Args(BaseModel):
            name: str = Field(description="snake_case, 3 to 40 characters")
            description: str = Field(
                description="What the tool does and what its input holds, for whoever calls it"
            )
            language: str = Field(description=", ".join(languages))
            code: str
            example: JsonObject = Field(description="A JSON object to try it on")

        async def make_tool(
            name: str, description: str, language: str, code: str, example: JsonObject
        ) -> str:
            name = _checked_name(name)
            if name in taken:
                raise ValueError(f"There is already a tool called {name}. Pick another name.")
            description = description.strip()
            if not description or len(description) > MAX_DESCRIPTION:
                raise ValueError(
                    f"Describe what the tool does in 1 to {MAX_DESCRIPTION} characters."
                )
            checked(language, code, limits, languages)
            given = input_of(example)
            shelved = await _settled(shelf.list(configurable))
            if all(t.name != name for t in shelved) and len(shelved) >= max_tools:
                raise ValueError(f"You have made {len(shelved)} tools; the limit is {max_tools}.")
            made = MadeTool(name, description, language, code)
            trial = await _run(sandbox, made, given, limits)
            output = format_result(trial, limits)
            if trial.status != EXITED or trial.exit_code != 0:
                return (
                    "The tool was not made: its trial on the example did not end normally.\n"
                    + output
                )
            if approve:
                approval = {
                    "type": "tool_approval",
                    "prompt": f'Keep the tool "{name}"?',
                    "tool": asdict(made),
                    "example": given,
                    "output": output,
                }
                yes, notes = kept(interrupt(approval))
                if not yes:
                    return _declined(notes)
            await _settled(shelf.save(configurable, made))
            forget_toolsets()
            return f"Made the tool {name}; it is ready to use now. Its trial printed:\n{output}"

        return StructuredTool.from_function(
            coroutine=make_tool,
            name=MAKE_TOOL,
            description=MAKE_TOOL_DESCRIPTION,
            args_schema=_Args,
        )

    def make_capability(
        configurable: dict, shelf: CapabilityShelf, known: set[str]
    ) -> StructuredTool:
        class _Args(BaseModel):
            name: str = Field(description="snake_case, 3 to 40 characters")
            description: str = Field(
                description="When it applies: the kind of job, for choosing it later"
            )
            instructions: str = Field(description="How to do the work, step by step")
            tools: list[str] | None = Field(
                default=None, description="The tools the instructions use, by name"
            )

        async def make(
            name: str, description: str, instructions: str, tools: list[str] | None = None
        ) -> str:
            name = _checked_name(name)
            if name in host_guides:
                raise ValueError(f"There is already a guide called {name}. Pick another name.")
            description = description.strip()
            if not description or len(description) > MAX_DESCRIPTION:
                raise ValueError(
                    f"Say when the capability applies in 1 to {MAX_DESCRIPTION} characters."
                )
            instructions = instructions.strip()
            if not instructions or len(instructions) > MAX_INSTRUCTIONS:
                raise ValueError(f"Write the instructions in 1 to {MAX_INSTRUCTIONS} characters.")
            uses = list(dict.fromkeys(t for t in (str(t).strip() for t in tools or []) if t))
            if len(uses) > MAX_USES:
                raise ValueError(f"A capability may use at most {MAX_USES} tools.")
            unknown = [t for t in uses if t not in known]
            if unknown:
                raise ValueError(
                    f"You have no tool called {', '.join(unknown)}. Make it first, or leave it out."
                )
            shelved = await _settled(shelf.list(configurable))
            if all(c.name != name for c in shelved) and len(shelved) >= max_capabilities:
                raise ValueError(
                    f"You have made {len(shelved)} capabilities; the limit is {max_capabilities}."
                )
            made = MadeCapability(name, description, instructions, uses)
            if approve:
                approval = {
                    "type": "capability_approval",
                    "prompt": f'Keep the capability "{name}"?',
                    "capability": asdict(made),
                }
                yes, notes = kept(interrupt(approval))
                if not yes:
                    return _declined(notes)
            await _settled(shelf.save(configurable, made))
            forget_toolsets()
            return (
                f"Made the capability {name}. When a job matches it, load it with "
                f"{GUIDANCE_TOOL} and follow it."
            )

        return StructuredTool.from_function(
            coroutine=make,
            name=MAKE_CAPABILITY,
            description=MAKE_CAPABILITY_DESCRIPTION,
            args_schema=_Args,
        )

    async def build(request: ToolRequest) -> list:
        shelved = await _settled(shelf.list(request.configurable))
        usable = [
            t
            for t in shelved
            if NAME.fullmatch(t.name) and t.name not in taken and t.language in languages
        ]
        tools: list = [make(request.configurable)] if making else []
        tools += [made_tool(sandbox, t, limits) for t in usable]
        if capabilities is None:
            return tools
        known = {*host_tools, *(t.name for t in usable)}
        served = dict(host_guides)
        for made in await _settled(capabilities.list(request.configurable)):
            if NAME.fullmatch(made.name) and made.name not in host_guides:
                served[made.name] = capability_guide(made)
        if making:
            tools.append(make_capability(request.configurable, capabilities, known))
        if served:
            tools.append(create_guidance_tool(served))
        return tools

    return ToolModule(
        name=TOOLMAKER_MODULE,
        build=build,
        policy=ToolPolicy(
            pausing=frozenset({MAKE_TOOL, MAKE_CAPABILITY} if approve else ()),
            untracked=frozenset({GUIDANCE_TOOL}),
            repeat_free=frozenset({GUIDANCE_TOOL}),
        ),
        labels={
            MAKE_TOOL: _label("Making a tool: "),
            MAKE_CAPABILITY: _label("Making a capability: "),
            GUIDANCE_TOOL: _guide_label,
        },
    )


__all__ = [
    "INPUT_FILE",
    "MAKE_CAPABILITY",
    "MAKE_CAPABILITY_DESCRIPTION",
    "MAKE_TOOL",
    "MAKE_TOOL_DESCRIPTION",
    "TOOLMAKER_MODULE",
    "CapabilityShelf",
    "MadeCapability",
    "MadeTool",
    "ToolShelf",
    "capability_guide",
    "input_of",
    "kept",
    "made_tool",
    "toolmaker_module",
]
