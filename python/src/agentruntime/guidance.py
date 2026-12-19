"""Guidance the agent loads by name when its work needs it (SPEC §25).

A guide is host-written instructions for one kind of work, too long to keep in
the system prompt for every turn. The ``load_guidance`` tool lists the guides
in its description; the guide's text is read when it is loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agentruntime.host import ToolPolicy, ToolRequest
from agentruntime.modules import ToolModule

GUIDANCE_MODULE = "guidance"
GUIDANCE_TOOL = "load_guidance"

GUIDANCE_DESCRIPTION = (
    "Load a guide: detailed instructions for one kind of work, kept out of your instructions "
    "until the work needs them. When the work in front of you matches a guide's description, "
    "load it before you start that work. A loaded guide stays in this conversation: don't "
    "load it again while you can still see it."
)


@dataclass(frozen=True)
class Guide:
    description: str
    text: str | Callable[[], str]

    def read(self) -> str:
        return self.text() if callable(self.text) else self.text


def describe(guides: Mapping[str, Guide]) -> str:
    lines = [f"- {name}: {guides[name].description.strip()}" for name in sorted(guides)]
    return "\n".join([GUIDANCE_DESCRIPTION, "", "Guides:", *lines])


def load(guides: Mapping[str, Guide], name: str) -> str:
    name = name.strip()
    guide = guides.get(name)
    if guide is None:
        return f'No guide named "{name}". The guides are: {", ".join(sorted(guides))}.'
    return guide.read()


class _Args(BaseModel):
    name: str = Field(description="The guide's name, as listed.")


def create_guidance_tool(guides: Mapping[str, Guide]) -> StructuredTool:
    async def load_guidance(name: str) -> str:
        return load(guides, name)

    return StructuredTool.from_function(
        coroutine=load_guidance,
        name=GUIDANCE_TOOL,
        description=describe(guides),
        args_schema=_Args,
    )


def guidance_module(
    guides: Mapping[str, Guide], *, when: Callable[[ToolRequest], bool] | None = None
) -> ToolModule:
    """The ``guidance`` module: ``load_guidance`` over ``guides``; off without guides."""
    tool = create_guidance_tool(guides)
    return ToolModule(
        name=GUIDANCE_MODULE,
        build=lambda request: [tool] if guides else [],
        policy=ToolPolicy(
            untracked=frozenset({GUIDANCE_TOOL}), repeat_free=frozenset({GUIDANCE_TOOL})
        ),
        when=when,
    )


__all__ = [
    "GUIDANCE_MODULE",
    "GUIDANCE_TOOL",
    "Guide",
    "create_guidance_tool",
    "describe",
    "guidance_module",
    "load",
]
