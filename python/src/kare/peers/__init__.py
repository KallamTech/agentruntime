"""Peers: KARE runtimes on different devices that ask each other and share boards.

Install with ``kare-ai[peers]``. See ``PEERS.md`` for the design and the wire protocol.
"""

from kare.peers.board import Board, BoardError
from kare.peers.contacts import ADDRESS_PREFIX, ContactAddress, make_address, read_address
from kare.peers.identity import Identity, check_number, peer_id, safety_number
from kare.peers.node import (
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
from kare.peers.ratchet import Ratchet, RatchetError
from kare.peers.relay import Relay
from kare.peers.screens import ScreenHost, ScreenLink, link_screen, read_screen_code, screen_code
from kare.peers.store import PeerStore, PeerStoreError
from kare.peers.tools import BoardPrompts, board_module, peers_module
from kare.peers.wire import MailHeld, PeerError, RpcError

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
