// Peers: KARE runtimes on different devices that ask each other and share boards (PEERS.md).

export { Board, BoardError, type Entry, type RoomDoc } from "./board.js";
export {
  ADDRESS_PREFIX,
  type ContactAddress,
  makeAddress,
  MAX_REQUEST_ID,
  openSealed,
  readAddress,
  sealTo,
} from "./contacts.js";
export { Discovery, type Nearby, PAIR_SERVICE, recognise, SERVICE, tag } from "./discovery.js";
export { b64, canonical, checkNumber, Identity, oneLine, peerId, safetyNumber, unb64 } from "./identity.js";
export {
  ASK_TOOL,
  CANCELED,
  COMPLETED,
  FINAL,
  DEFAULT_INSTRUCTIONS,
  DEFAULT_LIMITS,
  FAILED,
  grant,
  INPUT_REQUIRED,
  REJECTED,
  SUBMITTED,
  UNREACHABLE,
  VIA_CONTEXT,
  VIA_METADATA,
  viaOf,
  WORKING,
  PeerNode,
  type Approval,
  type Approver,
  type BlockedDevice,
  type Confirm,
  type ContactRequest,
  type OutgoingRequest,
  type Grant,
  type Pairing,
  type Peer,
  type PeerLimits,
  type PeerNodeOptions,
  type PeerRequest,
  type Presence,
  type PresenceStatus,
  PRESENCE_STATUSES,
  readPresence,
  type Reviewer,
  type Unattended,
  MAX_UNATTENDED,
  type Route,
} from "./node.js";
export { certificatePin, parseRelay, relayCheck, relayOpen, relayPost, relayRegister } from "./relay.js";
export {
  type Envelope,
  openEnvelope,
  Ratchet,
  RatchetError,
  type RatchetState,
  rootSecrets,
  seal,
  tokenHash,
  transcript,
} from "./ratchet.js";
export { PeerStore, PeerStoreError, type StoreGeneration } from "./store.js";
export { BoardPrompts, boardModule, CANCEL_TOOL, peersModule, POST_TOOL, READ_TOOL } from "./tools.js";
export { MailHeld, PeerError, RpcError } from "./wire.js";
export {
  linkScreen,
  readScreenCode,
  type Screen,
  type ScreenCode,
  screenCode,
  ScreenHost,
  type ScreenHostOptions,
  type ScreenRelayState,
  ScreenLink,
  SCREEN_CODE_PREFIX,
  SCREEN_INVITE_SECONDS,
} from "./screens.js";
export type { Json } from "./wire.js";
