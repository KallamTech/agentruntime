"""A Python peer node for the TypeScript interop tests, driven by JSON lines on stdin.

Each line is ``{"id", "cmd", ...}``; the answer is ``{"id", "ok": result}`` or
``{"id", "error": text}`` on stdout.
"""

import asyncio
import json
import sqlite3
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agentruntime.graph import create_agent_runtime
from agentruntime.modules import ModularTools, module_of
from agentruntime.peers import Grant, PeerLimits, PeerNode, PeerStore, Relay, peers_module
from agentruntime.peers import board as boards
from agentruntime.peers import ratchet as ratchets
from agentruntime.peers.discovery import tag
from agentruntime.peers.identity import Identity, b64, canonical, check_number, safety_number, unb64
from agentruntime.peers.relay import relay_auth_message, relay_post, serve
from agentruntime.testing import ScriptedChatModel, make_host, tool_call
from agentruntime.threads import MemoryThreadStore
from agentruntime.tools import ASK_USER


@tool
def search(topic: str) -> str:
    """Search the documents."""
    return f"[Document 1, Page 3] The {topic} is the 2024 lease."


state: dict = {"checks": [], "pairings": [], "calls": [], "relay_calls": [], "requests": [], "accepted": []}


def reply(item: dict) -> AIMessage:
    if "tool" in item:
        return tool_call(item["tool"], item["id"], **item.get("args", {}))
    return AIMessage(content=item["text"])


async def confirm(check: str, pairing) -> bool:
    state["checks"].append(check)
    state["pairings"].append(
        {"id": pairing.id, "name": pairing.name, "incoming": pairing.incoming, "nearby": pairing.nearby}
    )
    return True


async def allow(request) -> str:
    return "allow"


async def handle(message: dict):
    cmd = message["cmd"]
    node: PeerNode | None = state.get("node")
    if cmd == "start":
        answer_model = ScriptedChatModel(responses=[reply(r) for r in message.get("answers", [])])
        relay_token = message.get("relay_token")

        async def token():
            return relay_token

        node = PeerNode(
            message["folder"],
            name=message["name"],
            host=make_host(answer_model, []),
            modules={"docs": module_of("docs", [search]), "ask": ASK_USER},
            approve=allow,
            confirm_pairing=confirm,
            listen="127.0.0.1:0",
            relay=message.get("relay"),
            relay_token=token if relay_token else None,
            open_relay=bool(message.get("open_relay")),
            on_contact_request=lambda r: state["requests"].append(asdict(r)),
            on_accepted=lambda p: state["accepted"].append(p["id"]),
            store_key=unb64(message["store_key"]) if message.get("store_key") else None,
            discovery=bool(message.get("discovery")),
            limits=PeerLimits(retry_max_seconds=0.2, sync_seconds=0.2, mailbox_after_seconds=0.3),
        )
        ask_model = ScriptedChatModel(responses=[reply(r) for r in message.get("asks", [])])
        host = make_host(ask_model, ModularTools([peers_module(node)]))
        node.runtime = create_agent_runtime(MemoryThreadStore(), host=host)
        rpc = node._rpc

        async def recorded(peer, method, params):
            state["calls"].append({"peer": peer, "method": method, "params": params})
            return await rpc(peer, method, params)

        node._rpc = recorded
        await node.start()
        state["node"] = node
        return {"id": node.id, "key": b64(node.identity.public_key), "addresses": node.addresses}
    if cmd == "invite":
        return node.invite()
    if cmd == "address":
        return node.address()
    if cmd == "request":
        return asdict(await node.request(message["address"], message.get("note", "")))
    if cmd == "contact_requests":
        return state["requests"]
    if cmd == "allow":
        return (await node.allow(message["request"]))["id"]
    if cmd == "accepted":
        return state["accepted"]
    if cmd == "join":
        return (await node.join(message["code"]))["id"]
    if cmd == "set_visible":
        return await node.set_visible(message.get("seconds"))
    if cmd == "nearby":
        return node.nearby()
    if cmd == "pair_nearby":
        return (await node.pair_nearby(message["peer"], message.get("addresses")))["id"]
    if cmd == "checks":
        return state["checks"]
    if cmd == "pairings":
        return state["pairings"]
    if cmd == "peer":
        return node.peers.get(message["peer"])
    if cmd == "visible":
        return node.visible
    if cmd == "peers":
        return sorted(node.peers)
    if cmd == "grant":
        grant = Grant(
            modules=message.get("modules", []),
            approve="allow",
            escalate=bool(message.get("escalate")),
        )
        node.set_grant(message["peer"], grant)
        return True
    if cmd == "ask":
        return await node.ask(message["peer"], message["text"], thread_id="t1")
    if cmd == "asked":
        return node.asked.get(message["request"])
    if cmd == "answer_question":
        return node.answer_question(message["request"], message["answer"])
    if cmd == "turn":
        config = {"configurable": {"thread_id": "t1", "user_id": "u1"}}
        async for _ in node.runtime.astream(
            {"messages": [HumanMessage(content=message["text"])]}, config
        ):
            pass
        return True
    if cmd == "messages":
        values = await node.runtime.aget_state({"configurable": {"thread_id": "t1"}})
        return [
            {"type": m.type, "content": m.content if isinstance(m.content, str) else ""}
            for m in values.values.get("messages") or []
        ]
    if cmd == "set_addresses":
        node.set_addresses(message["peer"], message["addresses"])
        return True
    if cmd == "addresses":
        return node.peers[node.resolve(message["peer"])]["addresses"]
    if cmd == "relayed":
        return node._relay_link is not None
    if cmd == "create_room":
        return node.create_room(message["name"], message["members"])
    if cmd == "rooms":
        return sorted(node.boards)
    if cmd == "post":
        return await node.post(message["room"], message["key"], message["text"])
    if cmd == "render":
        board = node.boards.get(message["room"])
        return board.render(node.id) if board else None
    if cmd == "call":
        return await node.call(message["peer"], message["method"], message["params"])
    if cmd == "calls":
        return [c for c in state["calls"] if c["method"] == message.get("method", c["method"])]
    if cmd == "mail":
        # Envelopes from this node's session with ``peer``, posted in ``order``; the rest are lost.
        peer = node.peers[message["peer"]]
        session = ratchets.Ratchet.from_json(node.ratchets[peer["id"]])
        envelopes = [
            ratchets.seal(
                session, node.id, peer["id"], f"py-{i}", int(time.time()), {"method": message["method"], "params": {"n": i}}
            )
            for i in range(message["count"])
        ]
        node.ratchets[peer["id"]] = session.to_json()
        node._save("outbox")
        for i in message["order"]:
            await relay_post(node.relay, peer["id"], peer["post_token"], envelopes[i])
        return True
    if cmd == "set_own_addresses":
        node.addresses = message["addresses"]
        return True
    if cmd == "set_presence":
        node.set_presence(message["status"], message.get("team"))
        return True
    if cmd == "share_presence":
        node.share_presence(message["peer"], message["on"])
        return True
    if cmd == "presence_of":
        return node.presence_of(message["peer"])
    if cmd == "safety":
        return node.safety_number(message["peer"])
    if cmd == "safety_number":
        return safety_number(unb64(message["a"]), unb64(message["b"]))
    if cmd == "relay":
        expected = message["token"]

        async def authorize(kind, device, token):
            state["relay_calls"].append([kind, device, token])
            return token is not None and token.startswith(expected)

        relay = Relay(authorize=authorize, reauth_seconds=message.get("reauth", 900))
        server = await serve("127.0.0.1", 0, relay)
        state["relay"] = server
        return f"tcp://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    if cmd == "relay_items":
        db = sqlite3.connect(f"file:{message['db']}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute("SELECT * FROM mail").fetchall()]
        db.close()
        return [{**r, "envelope": json.loads(r["envelope"])} for r in rows]
    if cmd == "relay_calls":
        return state["relay_calls"]
    if cmd == "store_load":
        return PeerStore(Path(message["folder"]), unb64(message["key"])).load(message["name"], None)
    if cmd == "store_save":
        PeerStore(Path(message["folder"]), unb64(message["key"])).save(message["name"], message["value"])
        return True
    if cmd == "check_number":
        return check_number(
            message["a"], message["b"], unb64(message["na"]), unb64(message["nb"])
        )
    if cmd == "tag":
        return tag(unb64(message["secret"]), message["hour"])
    if cmd == "canonical":
        return canonical(message["value"]).decode()
    if cmd == "relay_auth":
        return relay_auth_message(message["nonce"], message["kind"], message["target"]).decode()
    if cmd == "room_valid":
        return boards.room_valid(message["doc"], unb64(message["key"]))
    if cmd == "new_room":
        creator = Identity.from_json(message["creator"])
        return boards.new_room(creator, message["name"], message["members"])
    if cmd == "entry_valid":
        keys = {message["author"]: unb64(message["key"])}
        return boards.entry_valid(message["entry"], keys)
    if cmd == "stop":
        if node is not None:
            await node.stop()
        return True
    raise ValueError(f"unknown command {cmd}")


async def main() -> None:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    pending: set = set()

    async def run(message: dict) -> None:
        try:
            out = {"id": message["id"], "ok": await handle(message)}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            out = {"id": message["id"], "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()

    while line := await reader.readline():
        if line.strip():
            task = asyncio.create_task(run(json.loads(line)))
            pending.add(task)
            task.add_done_callback(pending.discard)
    await asyncio.gather(*pending, return_exceptions=True)


asyncio.run(main())
