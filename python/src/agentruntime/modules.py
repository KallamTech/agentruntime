"""Tool modules: named sets of tools with the policy they need, chosen per run.

A host lists its modules once; each run may narrow them with a
:class:`ToolSelection` in ``configurable["tool_selection"]``. The engine
applies the selection to whatever tool provider the host uses, so a host
that is not built from modules can still be narrowed by tool name.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field, fields
from typing import Any, Awaitable, Callable, Iterable, Mapping, Sequence

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from agentruntime.host import ToolPolicy, ToolRequest, ToolSet
from agentruntime.runtime import step_progress

SELECTION_KEY = "tool_selection"

OPEN_TOOLS = "open_tools"
OPEN_TOOLS_MODULE = "open_tools"
OPEN_MODULES_KEY = "open_modules"

OPEN_TOOLS_DESCRIPTION = (
    "Open groups of tools. A group's tools are offered only once the group is open. When the "
    "work needs tools from a group below, open it first, then call them. An opened group "
    "stays open."
)

OPENED_ON_CALL = (
    "`{tool}` is in the {group} group, which wasn't open. It is open now: call `{tool}` again."
)

NO_POLICY = ToolPolicy()
OPEN_POLICY = ToolPolicy(untracked=frozenset({OPEN_TOOLS}))

ToolBuilder = Callable[[ToolRequest], Sequence[BaseTool] | Awaitable[Sequence[BaseTool]]]
# ``(configurable, store, prompt) -> text`` for a task's memory context (SPEC §11).
ModuleContext = Callable[[dict, Any, str], "str | Awaitable[str]"]


def merge_policies(*policies: ToolPolicy) -> ToolPolicy:
    """The union of each field."""
    return ToolPolicy(
        **{
            f.name: frozenset().union(*(getattr(p, f.name) for p in policies))
            for f in fields(ToolPolicy)
        }
    )


@dataclass(frozen=True)
class ToolModule:
    name: str
    build: ToolBuilder
    policy: ToolPolicy = NO_POLICY
    # Served by a third party; the guard treats its tools as outbound.
    external: bool = False
    # Whether the module applies to this request (a feature flag, the effort);
    # None: always, unless the run's selection drops it.
    when: Callable[[ToolRequest], bool] | None = None
    # Tools of other modules this one takes over while it is on.
    takes: frozenset[str] = frozenset()
    # Per tool: ``args -> label`` for its status line (None or empty: the next label).
    labels: Mapping[str, Callable[[Any], str | None]] = field(default_factory=dict)
    # Offered only once the agent opens it with ``open_tools`` (SPEC §27).
    deferred: bool = False
    # One line for ``open_tools``' list of groups.
    summary: str = ""
    # What a task with ``module_context`` shows of this module in its memory context.
    context: ModuleContext | None = None


class _OpenArgs(BaseModel):
    groups: list[str] = Field(description="The groups' names, as listed.")


def describe_groups(modules: Sequence[ToolModule]) -> str:
    lines = [f"- {m.name}: {m.summary.strip()}" for m in modules]
    return "\n".join([OPEN_TOOLS_DESCRIPTION, "", "Groups:", *lines])


async def _built(module: ToolModule, request: ToolRequest) -> Sequence[BaseTool]:
    built = module.build(request)
    if inspect.isawaitable(built):
        built = await built
    return built


def still_open(
    open_modules: Mapping[str, list], kept: Sequence[Any], turn: Sequence[Any]
) -> dict[str, list]:
    """The opened modules a compaction keeps open (SPEC §27)."""
    called: set[str] = set()
    named: set[str] = set()
    for message in [*kept, *turn]:
        for call in getattr(message, "tool_calls", None) or []:
            called.add(call.get("name"))
    for message in turn:
        for call in getattr(message, "tool_calls", None) or []:
            groups = (
                (call.get("args") or {}).get("groups") if call.get("name") == OPEN_TOOLS else None
            )
            if isinstance(groups, list):
                named.update(g.strip() for g in groups if isinstance(g, str))
    return {
        name: tools for name, tools in open_modules.items() if name in named or called & set(tools)
    }


def humanize(name: str, args: Any = None) -> str:
    """``search_documents`` -> ``Search documents``: a label function for hosts without one."""
    words = " ".join(name.replace("__", " ").replace("_", " ").split())
    return words[:1].upper() + words[1:] if words else name


@dataclass(frozen=True)
class ToolSelection:
    """Which modules and tools a run may use; names may be either."""

    # None: everything the host offers.
    only: frozenset[str] | None = None
    without: frozenset[str] = frozenset()

    @classmethod
    def of(cls, configurable: Mapping[str, Any]) -> ToolSelection | None:
        raw = configurable.get(SELECTION_KEY)
        if raw is None or isinstance(raw, ToolSelection):
            return raw
        only = raw.get("only")
        return cls(
            only=None if only is None else frozenset(only),
            without=frozenset(raw.get("without") or ()),
        )

    def allows(self, *names: str | None) -> bool:
        named = {n for n in names if n}
        if named & self.without:
            return False
        return self.only is None or bool(named & self.only)

    def to_config(self) -> dict:
        return {
            "only": None if self.only is None else sorted(self.only),
            "without": sorted(self.without),
        }


def selected(
    tools: Sequence[BaseTool], modules: Mapping[str, str], configurable: Mapping[str, Any]
) -> list[BaseTool]:
    """``tools`` narrowed to the run's selection; ``modules`` maps tool to module name."""
    selection = ToolSelection.of(configurable)
    if selection is None:
        return list(tools)
    return [t for t in tools if selection.allows(t.name, modules.get(t.name))]


class ModularTools:
    """A :class:`~agentruntime.host.ToolProvider` assembled from modules."""

    def __init__(
        self,
        modules: Iterable[ToolModule],
        *,
        policy: ToolPolicy = NO_POLICY,
        label: Callable[[str, Any], str] | None = None,
        new_turn: Callable[[dict], None] | None = None,
    ):
        self.modules = list(modules)
        names = [m.name for m in self.modules]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate module names: {names}")
        self.policy = merge_policies(
            policy,
            *(m.policy for m in self.modules),
            *([OPEN_POLICY] if any(m.deferred for m in self.modules) else []),
        )
        self._labels = {tool: build for m in self.modules for tool, build in m.labels.items()}
        self._label = label
        self._new_turn = new_turn

    def _active(self, request: ToolRequest) -> list[ToolModule]:
        selection = ToolSelection.of(request.configurable)
        return [
            module
            for module in self.modules
            if (module.when is None or module.when(request))
            and not (selection is not None and module.name in selection.without)
        ]

    @staticmethod
    def _deferring(request: ToolRequest) -> bool:
        selection = ToolSelection.of(request.configurable)
        return selection is None or selection.only is None

    def _closed(self, request: ToolRequest) -> list[ToolModule]:
        if not self._deferring(request):
            return []
        return [
            m for m in self._active(request) if m.deferred and m.name not in request.open_modules
        ]

    async def tools(self, request: ToolRequest) -> ToolSet:
        active = self._active(request)
        deferred = [m for m in active if m.deferred] if self._deferring(request) else []
        closed = {m.name for m in deferred if m.name not in request.open_modules}
        on = [m for m in active if m.name not in closed]
        tools: list[BaseTool] = []
        external: set[str] = set()
        modules: dict[str, str] = {}
        taken = {tool: m.name for m in on for tool in m.takes}
        for module in on:
            for tool in await _built(module, request):
                if taken.get(tool.name, module.name) != module.name:
                    continue
                if tool.name in modules:
                    raise ValueError(
                        f"tool {tool.name!r} in both {modules[tool.name]!r} and {module.name!r}"
                    )
                modules[tool.name] = module.name
                tools.append(tool)
                if module.external:
                    external.add(tool.name)
        if deferred:
            if OPEN_TOOLS in modules:
                raise ValueError(
                    f"tool {OPEN_TOOLS!r} in both {modules[OPEN_TOOLS]!r} and the engine"
                )
            tools.append(self._open_tool(deferred, request))
            modules[OPEN_TOOLS] = OPEN_TOOLS_MODULE
        return ToolSet(tools=tools, external=frozenset(external), modules=modules)

    async def _offered(self, module: ToolModule, request: ToolRequest) -> list[str]:
        selection = ToolSelection.of(request.configurable)
        return [
            t.name
            for t in await _built(module, request)
            if selection is None or selection.allows(t.name, module.name)
        ]

    async def deferred_module(
        self, name: str, request: ToolRequest
    ) -> tuple[str, list[str]] | None:
        """The closed deferred module that offers the tool ``name``, and its tools."""
        for module in self._closed(request):
            offered = await self._offered(module, request)
            if name in offered:
                return module.name, offered
        return None

    def _open_tool(self, deferred: list[ToolModule], request: ToolRequest) -> BaseTool:
        by_name = {m.name: m for m in deferred}
        listed = ", ".join(by_name)

        async def open_tools(groups: list[str]) -> str:
            progress = step_progress()
            opened = dict(progress.get(OPEN_MODULES_KEY, request.open_modules))
            wanted = list(dict.fromkeys(g.strip() for g in groups if g.strip()))
            if not wanted:
                return f"Name a group to open. The groups are: {listed}."
            lines = []
            unknown = False
            for name in wanted:
                module = by_name.get(name)
                if module is None:
                    lines.append(f'No group named "{name}".')
                    unknown = True
                elif name in opened:
                    lines.append(f"{name} is already open.")
                else:
                    offered = await self._offered(module, request)
                    if offered:
                        opened[name] = offered
                        lines.append(f"Opened {name}: {', '.join(offered)}.")
                    else:
                        lines.append(f"{name} has no tools to offer now.")
            if unknown:
                lines.append(f"The groups are: {listed}.")
            progress[OPEN_MODULES_KEY] = opened
            return "\n".join(lines)

        return StructuredTool.from_function(
            coroutine=open_tools,
            name=OPEN_TOOLS,
            description=describe_groups(deferred),
            args_schema=_OpenArgs,
        )

    def label(self, name: str, args: Any) -> str:
        build = self._labels.get(name)
        if build is not None:
            try:
                text = build(args)
            except Exception:
                text = None
            if text:
                return text
        return self._label(name, args) if self._label else name

    def new_turn(self, configurable: dict) -> None:
        if self._new_turn:
            self._new_turn(configurable)


@dataclass(frozen=True)
class _Fixed:
    tools: Sequence[BaseTool] = field(default_factory=tuple)

    def __call__(self, request: ToolRequest) -> Sequence[BaseTool]:
        return self.tools


def module_of(
    name: str, tools: Sequence[BaseTool], policy: ToolPolicy = NO_POLICY, **kwargs: Any
) -> ToolModule:
    """A module of fixed, request-independent tools."""
    return ToolModule(name=name, build=_Fixed(tuple(tools)), policy=policy, **kwargs)
