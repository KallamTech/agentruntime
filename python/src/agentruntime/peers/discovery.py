"""Finding paired devices on the local network with DNS-SD over mDNS.

Each device announces ``_kare-peer._tcp`` under a random name with one TXT value:
a tag made from its discovery secret (shared only with paired peers) and the hour.
Paired devices recognise it; anyone else sees a value that changes every hour.
Discovery only finds addresses: trust still comes from the pinned key.

While a device is visible it also announces ``_kare-pair._tcp`` with its name and id, so
nearby devices can list it and ask to pair (PEERS.md §5.1).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import os
import time

from agentruntime.peers import wire
from agentruntime.peers.identity import one_line, unb64

SERVICE = "_kare-peer._tcp.local."
PAIR_SERVICE = "_kare-pair._tcp.local."
MAX_FOUND = 64
MAX_RESOLVING = 256
# A listing drops out this long after its last announcement unless refreshed.
FOUND_SECONDS = 600


def tag(secret: bytes, hour: int | None = None) -> str:
    hour = int(time.time() // 3600) if hour is None else hour
    return hmac.new(secret, f"kare-discovery-v1\n{hour}".encode(), hashlib.sha256).hexdigest()[:32]


def recognise(peers: dict, value: str) -> str | None:
    hour = int(time.time() // 3600)
    for peer in peers.values():
        secret = peer.get("discovery")
        if secret and value in (tag(unb64(secret), hour), tag(unb64(secret), hour - 1)):
            return peer["id"]
    return None


def announced_addresses(addresses: list[str]) -> list[bytes]:
    """The IPv4 addresses among a node's ``host:port`` ones; a host name isn't announced."""
    found = []
    for address in addresses:
        try:
            ip = ipaddress.IPv4Address(address.rpartition(":")[0])
        except ValueError:
            continue
        if not ip.is_loopback:
            found.append(ip.packed)
    return found or [ipaddress.IPv4Address("127.0.0.1").packed]


class Discovery:
    def __init__(self, node):
        self.node = node
        self._zc = None
        self._browser = None
        self._info = None
        self._pair_info = None
        self._pair_browser = None
        self._names: dict[str, str] = {}
        self._task: asyncio.Task | None = None
        self._resolving: set[asyncio.Task] = set()

    async def start(self, port: int) -> None:
        from zeroconf.asyncio import AsyncServiceBrowser, AsyncZeroconf

        self._zc = AsyncZeroconf()
        self._port = port
        self._addresses = announced_addresses(self.node.addresses)
        await self._announce()
        self._browser = AsyncServiceBrowser(self._zc.zeroconf, SERVICE, handlers=[self._changed])
        self._pair_browser = AsyncServiceBrowser(
            self._zc.zeroconf, PAIR_SERVICE, handlers=[self._pair_changed]
        )
        await self.set_visible(self.node._visible_until)
        self._task = asyncio.create_task(self._rotate())

    async def _announce(self) -> None:
        from zeroconf import ServiceInfo

        if self._info is not None:
            await (await self._zc.async_unregister_service(self._info))
        self._info = ServiceInfo(
            SERVICE,
            f"{os.urandom(8).hex()}.{SERVICE}",
            addresses=self._addresses,
            port=self._port,
            properties={"t": tag(self.node.discovery_key)},
        )
        await (await self._zc.async_register_service(self._info))

    async def set_visible(self, until: float) -> None:
        from zeroconf import ServiceInfo

        if self._pair_info is not None:
            await (await self._zc.async_unregister_service(self._pair_info))
            self._pair_info = None
        if until <= time.time():
            return
        self._pair_info = ServiceInfo(
            PAIR_SERVICE,
            f"{os.urandom(8).hex()}.{PAIR_SERVICE}",
            addresses=self._addresses,
            port=self._port,
            properties={"n": self.node.name[:64], "id": self.node.id},
        )
        await (await self._zc.async_register_service(self._pair_info))

    def _pair_changed(self, zeroconf, service_type, name, state_change) -> None:
        from zeroconf import ServiceStateChange

        if state_change is ServiceStateChange.Removed:
            gone = self._names.pop(name, None)
            if gone is not None:
                self.node.found.pop(gone, None)
            return
        if len(self._resolving) >= MAX_RESOLVING:
            return
        task = asyncio.ensure_future(self._resolve_pair(name))
        self._resolving.add(task)
        task.add_done_callback(self._resolving.discard)

    async def _resolve_pair(self, name: str) -> None:
        from zeroconf.asyncio import AsyncServiceInfo

        info = AsyncServiceInfo(PAIR_SERVICE, name)
        if not await info.async_request(self._zc.zeroconf, 3000):
            return
        props = info.properties or {}
        their_id = (props.get(b"id") or b"").decode(errors="replace")
        if len(their_id) != 64 or any(c not in "0123456789abcdef" for c in their_id):
            return
        found = self.node.found
        now = time.time()
        for stale in [i for i, d in found.items() if d["until"] <= now]:
            del found[stale]
        if their_id not in found and len(found) >= MAX_FOUND:
            del found[min(found, key=lambda i: found[i]["until"])]
        # One name per listed device, so an old name's withdrawal can't drop its newer
        # announcement and the map stays as small as the list.
        self._names = {n: i for n, i in self._names.items() if i != their_id and i in found}
        self._names[name] = their_id
        self.node.found[their_id] = {
            "id": their_id,
            "name": one_line((props.get(b"n") or b"").decode(errors="replace"), 64)
            or their_id[:12],
            "addresses": [f"{a}:{info.port}" for a in info.parsed_addresses()[:4]],
            "until": now + FOUND_SECONDS,
        }

    async def _rotate(self) -> None:
        while True:
            await asyncio.sleep(3600 - time.time() % 3600 + 1)
            await self._announce()

    def _changed(self, zeroconf, service_type, name, state_change) -> None:
        if len(self._resolving) >= MAX_RESOLVING:
            return
        task = asyncio.ensure_future(self._resolve(name))
        self._resolving.add(task)
        task.add_done_callback(self._resolving.discard)

    async def _resolve(self, name: str) -> None:
        from zeroconf.asyncio import AsyncServiceInfo

        info = AsyncServiceInfo(SERVICE, name)
        if not await info.async_request(self._zc.zeroconf, 3000):
            return
        value = (info.properties or {}).get(b"t", b"").decode()
        peer = recognise(self.node.peers, value)
        if peer is None:
            return
        known = self.node.peers[peer].get("addresses") or []
        found = []
        for address in info.parsed_addresses()[:4]:
            candidate = f"{address}:{info.port}"
            if candidate in known:
                continue
            # The tag is broadcast and can be replayed: keep an address only once the
            # device there proves the pinned key.
            try:
                link = await asyncio.wait_for(wire.connect(self.node.identity, candidate, peer), 5)
            except Exception:
                continue
            await link.close()
            found.append(candidate)
        if found:
            self.node.set_addresses(peer, [*found, *known][:16])
            self.node._wake.set()

    async def stop(self) -> None:
        for task in [*self._resolving, *([self._task] if self._task else [])]:
            task.cancel()
        await asyncio.gather(*self._resolving, return_exceptions=True)
        for browser in (self._browser, self._pair_browser):
            if browser is not None:
                await browser.async_cancel()
        if self._zc is not None:
            for info in (self._info, self._pair_info):
                if info is not None:
                    await (await self._zc.async_unregister_service(info))
            await self._zc.async_close()
