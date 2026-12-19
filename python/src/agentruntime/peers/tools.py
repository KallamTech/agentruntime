"""What the agent gets: ``ask_peer`` and ``cancel_peer_request``, ``post``, and the board."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import StructuredTool

from agentruntime.context import ENGINE_KEYS
from agentruntime.host import ToolPolicy
from agentruntime.modules import ToolModule
from agentruntime.peers.identity import one_line
from agentruntime.peers.node import ASK_TOOL, VIA_CONTEXT, VIA_METADATA, PeerNode, via_of

CANCEL_TOOL = "cancel_peer_request"
POST_TOOL = "post"
_KEPT_ENGINE_KEYS = ("user_id", "session_id")


def _context(configurable: dict) -> dict:
    """The run keys a reply's run needs again: the host's, and the user and session."""
    kept = {}
    for key, value in configurable.items():
        if key in ENGINE_KEYS and key not in _KEPT_ENGINE_KEYS:
            continue
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        kept[key] = value
    return kept


def peers_module(node: PeerNode) -> ToolModule:
    """``ask_peer`` sends data off the device, so the module is ``external``: the guard
    treats it as outbound."""

    def build(request) -> list:
        configurable = request.configurable
        names = sorted(p["name"] for p in node.peers.values())

        async def ask_peer(peer: str, request: str) -> str:
            request_id = await node.ask(
                peer,
                request,
                thread_id=str(configurable["thread_id"]),
                context=_context(configurable),
                via=via_of({VIA_METADATA: configurable.get(VIA_CONTEXT)}),
            )
            name = node.peers[node.resolve(peer)]["name"]
            return (
                f"Sent to {name} as request {request_id}. Their agent's reply will arrive as a "
                "message; carry on meanwhile and tell the user it was sent."
            )

        async def cancel_peer_request(request: str) -> str:
            if await node.cancel(request):
                return f"Cancelled request {request}."
            return f"No open request {request}."

        return [
            StructuredTool.from_function(
                coroutine=ask_peer,
                name=ASK_TOOL,
                description=(
                    "Ask a colleague's agent anything, on their device: a question, something it did "
                    "or knows, or a task; it answers with what it has. Write the request so it stands on its own; it leaves "
                    "this device. The reply arrives later as a message. Colleagues: "
                    + (", ".join(names) or "none paired")
                    + "."
                ),
            ),
            StructuredTool.from_function(
                coroutine=cancel_peer_request,
                name=CANCEL_TOOL,
                description="Cancel a request sent with ask_peer that is no longer needed.",
            ),
        ]

    return ToolModule(
        name="peers",
        build=build,
        external=True,
        policy=ToolPolicy(untracked=frozenset({CANCEL_TOOL})),
    )


READ_TOOL = "read_board"


def board_module(node: PeerNode, room: str) -> ToolModule:
    """``read_board`` and ``post``. External: reading brings in other members' text, so the
    turn counts as having read outside content, and posting shares data off the device."""

    def build(request) -> list:
        async def read_board() -> str:
            board = node.boards.get(room)
            return (board.render(node.id) if board else "") or "The board is empty."

        async def post(key: str, text: str) -> str:
            return await node.post(room, key, text)

        name = one_line(node.boards[room].doc["name"], 80)
        return [
            StructuredTool.from_function(
                coroutine=read_board,
                name=READ_TOOL,
                description=f"Read the shared board of the room {name}: what its members posted.",
            ),
            StructuredTool.from_function(
                coroutine=post,
                name=POST_TOOL,
                description=(
                    f"Share an entry on the board of the room {name}, which its members and their "
                    "agents see: a finding, a decision, where something is. Writing a key again "
                    "replaces your entry; an empty text removes it. Only you write your entries."
                ),
            ),
        ]

    return ToolModule(
        name="board",
        build=build,
        external=True,
        policy=ToolPolicy(untracked=frozenset({POST_TOOL, READ_TOOL})),
    )


class BoardPrompts:
    """``prompts`` with a line about the room's board after the memory context. Only the room
    name (signed by its creator) and a count reach the prompt; the entries come through
    ``read_board``."""

    def __init__(self, prompts: Any, node: PeerNode, room: str):
        self._prompts = prompts
        self._node = node
        self._room = room

    def __getattr__(self, name: str) -> Any:
        return getattr(self._prompts, name)

    async def memory_context(self, configurable, store, **kwargs) -> str:
        memory = await self._prompts.memory_context(configurable, store, **kwargs)
        board = self._node.boards.get(self._room)
        shown = board.summary(self._node.id) if board else ""
        return "\n\n".join(part for part in (memory, shown) if part)
