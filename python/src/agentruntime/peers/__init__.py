"""Peers: runtimes on different devices that ask each other and share boards.

Install with ``kallam-agentruntime[peers]``. See ``PEERS.md`` for the design and the wire protocol.
"""

from agentruntime.peers.board import Board, BoardError
from agentruntime.peers.contacts import ADDRESS_PREFIX, ContactAddress, make_address, read_address
from agentruntime.peers.identity import Identity, check_number, peer_id, safety_number
from agentruntime.peers.node import (
    ASK_TOOL,
    CANCELED,
    COMPLETED,
    FAILED,
    INPUT_REQUIRED,
    PRESENCE_STATUSES,
    REJECTED,
    SUBMITTED,
    UNREACHABLE,
    VIA_CONTEXT,
    VIA_METADATA,
    WORKING,
    Approval,
    ContactRequest,
    Grant,
    OutgoingRequest,
    Pairing,
    PeerLimits,
    PeerNode,
    PeerRequest,
    read_presence,
    via_of,
)
from agentruntime.peers.ratchet import Ratchet, RatchetError
from agentruntime.peers.relay import Relay
from agentruntime.peers.screens import (
    ScreenHost,
    ScreenLink,
    link_screen,
    read_screen_code,
    screen_code,
)
from agentruntime.peers.store import PeerStore, PeerStoreError
from agentruntime.peers.tools import BoardPrompts, board_module, peers_module
from agentruntime.peers.wire import MailHeld, PeerError, RpcError

__all__ = [
    "ADDRESS_PREFIX",
    "ASK_TOOL",
    "CANCELED",
    "COMPLETED",
    "FAILED",
    "INPUT_REQUIRED",
    "PRESENCE_STATUSES",
    "REJECTED",
    "SUBMITTED",
    "UNREACHABLE",
    "WORKING",
    "Approval",
    "Board",
    "BoardError",
    "BoardPrompts",
    "ContactAddress",
    "ContactRequest",
    "Grant",
    "Pairing",
    "Identity",
    "MailHeld",
    "OutgoingRequest",
    "PeerError",
    "PeerLimits",
    "PeerNode",
    "PeerRequest",
    "PeerStore",
    "PeerStoreError",
    "Ratchet",
    "RatchetError",
    "Relay",
    "RpcError",
    "ScreenHost",
    "ScreenLink",
    "board_module",
    "check_number",
    "peer_id",
    "link_screen",
    "make_address",
    "peers_module",
    "read_address",
    "read_presence",
    "via_of",
    "VIA_CONTEXT",
    "VIA_METADATA",
    "read_screen_code",
    "safety_number",
    "screen_code",
]
