"""The engine's own tools, as modules a host may include or leave out."""

from agentruntime.host import EngineLimits, ToolPolicy
from agentruntime.modules import ToolModule
from agentruntime.plan import PLAN
from agentruntime.scratchpad import NOTE_TOOL, SCRATCHPAD_MODULE, create_note_tool
from agentruntime.tools.ask_user import create_ask_user_tool
from agentruntime.tools.calc import create_calc_tool
from agentruntime.tools.cite_sources import create_sources_tool
from agentruntime.tools.stop_job import create_stop_job_tool

ASK_USER = ToolModule(
    name="ask_user",
    build=lambda request: [create_ask_user_tool()],
    policy=ToolPolicy(
        pausing=frozenset({"ask_user"}),
        untracked=frozenset({"ask_user"}),
    ),
)

CALC = ToolModule(
    name="calc",
    build=lambda request: [create_calc_tool()],
    policy=ToolPolicy(
        untracked=frozenset({"calc"}),
        repeat_free=frozenset({"calc"}),
    ),
)

CITATIONS = ToolModule(
    name="citations",
    build=lambda request: [create_sources_tool(request.sources)],
    policy=ToolPolicy(
        untracked=frozenset({"cite_sources"}),
        repeat_free=frozenset({"cite_sources"}),
    ),
)

JOBS = ToolModule(
    name="jobs",
    build=lambda request: [create_stop_job_tool()],
    policy=ToolPolicy(untracked=frozenset({"stop_job"})),
)

SCRATCHPAD = ToolModule(
    name=SCRATCHPAD_MODULE,
    build=lambda request: [
        create_note_tool(
            request.scratchpad,
            (request.host.limits if request.host else EngineLimits()).scratchpad_chars,
        )
    ],
    policy=ToolPolicy(untracked=frozenset({NOTE_TOOL})),
)

BUILTIN_MODULES = (ASK_USER, CALC, CITATIONS)

__all__ = ["ASK_USER", "BUILTIN_MODULES", "CALC", "CITATIONS", "JOBS", "PLAN", "SCRATCHPAD"]
