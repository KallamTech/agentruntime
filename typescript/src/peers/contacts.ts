// Addresses and requests (PEERS.md §5.2): a device publishes an address, as a phone number,
// and another device holding it sends a request through the relay's mailbox. The owner allows
// it, and the accept goes back the same way. Requests and accepts are sealed to a key the
// address (or the request) pins, and signed by the sender's device key.

import crypto from "node:crypto";

import {
  b64,
  canonical,
  checkedKey,
  type Identity,
  keyBytes,
  peerId,
  signatureBytes,
  strictUnb64,
  verify,
  wellFormed,
} from "./identity.js";
import { dh, generate, publicOf } from "./ratchet.js";
import { PeerError } from "./wire.js";

type Json = Record<string, unknown>;

export const ADDRESS_PREFIX = "KARE2.";
export const ADDRESS_CONTEXT = "kare-address-v1";
export const REQUEST_VERSION = "kare-request-v1";
export const ACCEPT_VERSION = "kare-accept-v1";
/** Characters of the note a request carries. */
export const MAX_NOTE_CHARS = 500;
/** Characters of a request's id. */
export const MAX_REQUEST_ID = 128;
/** A request is kept pending this long, and one dated earlier is dropped. */
export const REQUEST_SECONDS = 7 * 24 * 3600;
/** Pending requests kept, the oldest giving way. */
export const MAX_PENDING = 64;
/** Blocked devices kept, the oldest giving way. */
export const MAX_BLOCKED = 1024;
/** Outgoing requests kept, the oldest giving way: each holds a delivery token at the relay. */
export const MAX_OUTGOING = 64;

const NONCE_BYTES = 12;
const ADDRESS_FIELDS = "at,id,k,n,r,sig,t,v,x";
const REQUEST_FIELDS = "addresses,at,discovery,from,id,key,name,nb,note,rb,sig,to,token,v";
const ACCEPT_FIELDS = "addresses,at,discovery,from,na,ra,request,sig,to,token,v";

/** A device's address as read (PEERS.md §5.2): keys and the token are b64. */
export interface ContactAddress {
  name: string;
  id: string;
  /** The device's Ed25519 key. */
  key: string;
  /** Its contact key's public half, requests are sealed to. */
  contact: string;
  /** Its request token, requests are posted under. */
  token: string;
  relay: string;
  at: number;
}

const isObject = (value: unknown): value is Json =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const fieldsAre = (value: Json, fields: string): boolean => Object.keys(value).sort().join() === fields;

const text = (value: unknown): value is string => typeof value === "string" && wellFormed(value);

const isKey = (value: unknown): boolean => checkedKey(value) !== "";

/** A note a request can carry: a string of at most `MAX_NOTE_CHARS` characters, with a UTF-8 form. */
export const noteValid = (value: unknown): value is string => text(value) && [...value].length <= MAX_NOTE_CHARS;

function isSignature(value: unknown): boolean {
  try {
    signatureBytes(value);
    return true;
  } catch {
    return false;
  }
}

/** `body` with `sig`: the identity's signature over `<context>\n` + its canonical JSON. */
export function signed(identity: Identity, context: string, body: Json): Json {
  const sig = identity.sign(Buffer.concat([Buffer.from(`${context}\n`), canonical(body)]));
  return { ...body, sig: b64(sig) };
}

/** Whether `value`'s `sig` is `key`'s over `<context>\n` + the canonical JSON without it. */
export function signatureValid(context: string, value: Json, key: Uint8Array): boolean {
  const { sig, ...body } = value;
  try {
    return verify(key, signatureBytes(sig), Buffer.concat([Buffer.from(`${context}\n`), canonical(body)]));
  } catch {
    return false;
  }
}

/** The address of `identity`: `KARE2.` + b64 of its signed canonical JSON. */
export function makeAddress(
  identity: Identity,
  contact: Uint8Array,
  token: Uint8Array,
  relay: string,
  at: number,
): string {
  const body = {
    v: 2,
    n: identity.name,
    id: identity.id,
    k: b64(identity.publicKey),
    x: b64(contact),
    t: b64(token),
    r: relay,
    at,
  };
  return ADDRESS_PREFIX + b64(canonical(signed(identity, ADDRESS_CONTEXT, body)));
}

/** An address checked as PEERS.md §5.2 says, `relay` being this device's own; throws a
 * `PeerError` that says what is wrong. */
export function readAddress(address: string, relay: string | null): ContactAddress {
  const trimmed = String(address).trim();
  if (!trimmed.startsWith(ADDRESS_PREFIX)) throw new PeerError("not an AgentRuntime address");
  let value: unknown;
  try {
    value = JSON.parse(
      new TextDecoder("utf-8", { fatal: true }).decode(strictUnb64(trimmed.slice(ADDRESS_PREFIX.length))),
    );
  } catch {
    throw new PeerError("the address is damaged: it does not decode");
  }
  if (
    !isObject(value) ||
    !fieldsAre(value, ADDRESS_FIELDS) ||
    value.v !== 2 ||
    !text(value.n) ||
    !text(value.id) ||
    !isKey(value.k) ||
    !isKey(value.x) ||
    !isKey(value.t) ||
    !text(value.r) ||
    !Number.isSafeInteger(value.at) ||
    !isSignature(value.sig)
  ) {
    throw new PeerError("the address is damaged: its fields are not an address's");
  }
  const key = keyBytes(value.k);
  if (peerId(key) !== value.id) throw new PeerError("the address is damaged: its id is not its key's");
  if (!signatureValid(ADDRESS_CONTEXT, value, key))
    throw new PeerError("the address is damaged: its signature does not check out");
  if (!relay) throw new PeerError("this device has no relay: an address is reached only through its relay");
  if (value.r !== relay) {
    throw new PeerError(`the address is reached through another relay (${value.r}), not this device's (${relay})`);
  }
  return {
    name: value.n as string,
    id: value.id as string,
    key: value.k as string,
    contact: value.x as string,
    token: value.t as string,
    relay: value.r as string,
    at: value.at as number,
  };
}

function hkdf(ikm: Uint8Array, info: Uint8Array): Buffer {
  return Buffer.from(crypto.hkdfSync("sha256", ikm, Buffer.alloc(0), info, 32));
}

const label = (kind: "req" | "acc") => (kind === "req" ? REQUEST_VERSION : ACCEPT_VERSION);

/** A request (`req`) or an accept (`acc`) sealed to `recipient`: ChaCha20-Poly1305 under
 * HKDF-SHA256 of X25519(e, recipient), info `<version>\n` ‖ e ‖ recipient, with e ‖ n as
 * associated data. `ephemeral` and `nonce` are made when not given (tests fix them). */
export function sealTo(
  kind: "req" | "acc",
  recipient: Uint8Array,
  plaintext: Json,
  ephemeral: Uint8Array = generate(),
  nonce: Uint8Array = crypto.randomBytes(NONCE_BYTES),
): Json {
  const e = publicOf(ephemeral);
  const key = hkdf(dh(ephemeral, recipient), Buffer.concat([Buffer.from(`${label(kind)}\n`), e, recipient]));
  const data = canonical(plaintext);
  const cipher = crypto.createCipheriv("chacha20-poly1305", key, nonce, { authTagLength: 16 });
  cipher.setAAD(Buffer.concat([e, nonce]), { plaintextLength: data.length });
  const ct = Buffer.concat([cipher.update(data), cipher.final(), cipher.getAuthTag()]);
  return { [kind]: 1, e: b64(e), n: b64(nonce), ct: b64(ct) };
}

/** The JSON object sealed in `envelope` to the key pair of `own` (private); throws when it
 * is not one or doesn't open. */
export function openSealed(kind: "req" | "acc", own: Uint8Array, envelope: unknown): Json {
  if (!isObject(envelope) || envelope[kind] !== 1) throw new PeerError("not a sealed message");
  const recipient = publicOf(own);
  try {
    const e = keyBytes(envelope.e);
    const nonce = strictUnb64(envelope.n);
    const ct = strictUnb64(envelope.ct);
    if (nonce.length !== NONCE_BYTES || ct.length < 16) throw new Error("bad sizes");
    const key = hkdf(dh(own, e), Buffer.concat([Buffer.from(`${label(kind)}\n`), e, recipient]));
    const decipher = crypto.createDecipheriv("chacha20-poly1305", key, nonce, { authTagLength: 16 });
    decipher.setAAD(Buffer.concat([e, nonce]), { plaintextLength: ct.length - 16 });
    decipher.setAuthTag(ct.subarray(-16));
    const plain = Buffer.concat([decipher.update(ct.subarray(0, -16)), decipher.final()]);
    const value: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(plain));
    if (!isObject(value)) throw new Error("not an object");
    return value;
  } catch {
    throw new PeerError("the sealed message does not open");
  }
}

const addressList = (value: unknown): boolean => Array.isArray(value) && value.every(text);

/** A request's fields have the right types (PEERS.md §5.2, §8.1's checks); the signature and
 * who it is from and to are checked apart. */
export function requestFields(value: Json): boolean {
  return (
    fieldsAre(value, REQUEST_FIELDS) &&
    value.v === REQUEST_VERSION &&
    text(value.id) &&
    value.id.length > 0 &&
    [...value.id].length <= MAX_REQUEST_ID &&
    text(value.from) &&
    isKey(value.key) &&
    text(value.name) &&
    text(value.to) &&
    Number.isSafeInteger(value.at) &&
    isKey(value.rb) &&
    isKey(value.nb) &&
    isKey(value.token) &&
    isKey(value.discovery) &&
    addressList(value.addresses) &&
    noteValid(value.note) &&
    isSignature(value.sig)
  );
}

/** An accept's fields have the right types. */
export function acceptFields(value: Json): boolean {
  return (
    fieldsAre(value, ACCEPT_FIELDS) &&
    value.v === ACCEPT_VERSION &&
    text(value.request) &&
    text(value.from) &&
    text(value.to) &&
    Number.isSafeInteger(value.at) &&
    isKey(value.ra) &&
    isKey(value.na) &&
    isKey(value.token) &&
    isKey(value.discovery) &&
    addressList(value.addresses) &&
    isSignature(value.sig)
  );
}
