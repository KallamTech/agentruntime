// Screens (PEERS.md §13): a device's owner opens it from another screen, such as a phone's
// browser, through the relay. The screen pairs once by a code and then links with an end-to-end
// encrypted channel that the relay only forwards. Everything here uses only what browsers'
// WebCrypto has (Ed25519, X25519, HKDF-SHA256, AES-256-GCM), so a page can be the other side.

import * as crypto from "node:crypto";
import type { Duplex } from "node:stream";

import { log } from "../log.js";
import { b64, type Identity, keyBytes, oneLine, peerId, unb64, verify } from "./identity.js";
import { relayHello, relayRegister, type RelayHost } from "./relay.js";
import { PeerStore, type StoreGeneration } from "./store.js";
import { Frames, type Json, PeerError } from "./wire.js";

export const SCREEN_CODE_PREFIX = "KARESCREEN1.";
/** How long an invitation's code works. */
export const SCREEN_INVITE_SECONDS = 600;
/** Invitations open at once (the relay keeps at most 8 tickets per device). */
export const MAX_SCREEN_INVITES = 4;
/** Paired screens a device keeps (the relay lets in at most 64 callers). */
export const MAX_SCREENS = 32;
/** How long each step of a link's handshake may take (frames count time in milliseconds). */
const HANDSHAKE_MS = 10_000;

/** What a screen learns from the code: the device, where to reach it, and two one-time secrets. */
export interface ScreenCode {
  /** The device's name, shown on the screen. */
  n: string;
  /** The device's screen id. */
  id: string;
  /** The relay to reach it through. */
  r: string;
  /** The ticket the relay lets the first link in with (it sees it). */
  t: string;
  /** The secret the screen proves it holds (the relay never sees it). */
  s: string;
}

export interface Screen {
  id: string;
  key: string;
  name: string;
  paired_at: number;
}

const now = () => Date.now() / 1000;

/** Equal strings, compared in constant time. */
function same(a: string, b: string): boolean {
  const [x, y] = [Buffer.from(a), Buffer.from(b)];
  return x.length === y.length && crypto.timingSafeEqual(x, y);
}
const text = (s: string) => Buffer.from(s, "utf8");

/** `KARESCREEN1.` + b64 of the code's JSON. */
export function screenCode(code: ScreenCode): string {
  return SCREEN_CODE_PREFIX + b64(text(JSON.stringify(code)));
}

export function readScreenCode(value: string): ScreenCode {
  const trimmed = value.trim();
  if (!trimmed.startsWith(SCREEN_CODE_PREFIX)) throw new PeerError("not a screen code");
  let code: Record<string, unknown>;
  try {
    code = JSON.parse(unb64(trimmed.slice(SCREEN_CODE_PREFIX.length)).toString("utf8")) as Record<string, unknown>;
  } catch {
    throw new PeerError("not a screen code");
  }
  const { n, id, r, t, s } = code;
  if (
    typeof n !== "string" ||
    typeof id !== "string" ||
    !/^[0-9a-f]{64}$/.test(id) ||
    typeof r !== "string" ||
    typeof t !== "string" ||
    typeof s !== "string"
  )
    throw new PeerError("not a screen code");
  keyBytes(t);
  keyBytes(s);
  return { n: oneLine(n, 64), id, r, t, s };
}

// ------------------------------------------------------------------ the handshake

/** The screen's proof, on its first link, that it read the code: HMAC-SHA256 under the code's secret. */
export function screenPairProof(secret: Uint8Array, deviceId: string, screenId: string, screenEph: string): string {
  return b64(
    crypto.createHmac("sha256", secret).update(`kare-screen-pair-v1\n${deviceId}\n${screenId}\n${screenEph}`).digest(),
  );
}

/** What the device signs: both ids and both ephemeral keys. */
export function deviceSignedText(deviceId: string, screenId: string, screenEph: string, deviceEph: string): Buffer {
  return text(`kare-screen-v1\n${deviceId}\n${screenId}\n${screenEph}\n${deviceEph}`);
}

/** What the screen signs. */
export function screenSignedText(deviceId: string, screenId: string, screenEph: string, deviceEph: string): Buffer {
  return text(`kare-screen-auth-v1\n${deviceId}\n${screenId}\n${screenEph}\n${deviceEph}`);
}

/** `[to the device, to the screen]`: HKDF-SHA256 over the X25519 secret, salted with both keys. */
export function screenKeys(shared: Uint8Array, screenEph: string, deviceEph: string): [Buffer, Buffer] {
  const salt = crypto.createHash("sha256").update(`kare-screen-v1\n${screenEph}\n${deviceEph}`).digest();
  const keys = Buffer.from(crypto.hkdfSync("sha256", shared, salt, "kare-screen-keys-v1", 64));
  return [keys.subarray(0, 32), keys.subarray(32)];
}

const X25519_SPKI = Buffer.from("302a300506032b656e032100", "hex");

function x25519(): { privateKey: crypto.KeyObject; public: string } {
  const pair = crypto.generateKeyPairSync("x25519");
  return {
    privateKey: pair.privateKey,
    public: b64(pair.publicKey.export({ type: "spki", format: "der" }).subarray(12)),
  };
}

function agree(mine: crypto.KeyObject, theirs: string): Buffer {
  const raw = keyBytes(theirs);
  const publicKey = crypto.createPublicKey({ key: Buffer.concat([X25519_SPKI, raw]), format: "der", type: "spki" });
  const shared = crypto.diffieHellman({ privateKey: mine, publicKey });
  if (shared.every((b) => b === 0)) throw new PeerError("a weak key");
  return shared;
}

/** One direction of the channel: AES-256-GCM, the nonce a counter from 0, the direction as AAD. */
export class Sealer {
  private counter = 0n;

  constructor(
    private readonly key: Uint8Array,
    private readonly direction: "s2d" | "d2s",
  ) {}

  private nonce(): Buffer {
    const nonce = Buffer.alloc(12);
    nonce.writeBigUInt64BE(this.counter, 4);
    this.counter += 1n;
    return nonce;
  }

  seal(value: Json): string {
    const cipher = crypto.createCipheriv("aes-256-gcm", this.key, this.nonce());
    cipher.setAAD(text(`kare-screen-${this.direction}`));
    const body = Buffer.concat([cipher.update(text(JSON.stringify(value))), cipher.final()]);
    return b64(Buffer.concat([body, cipher.getAuthTag()]));
  }

  open(sealed: unknown): Json {
    if (typeof sealed !== "string") throw new PeerError("not a sealed message");
    const bytes = unb64(sealed);
    if (bytes.length < 16) throw new PeerError("not a sealed message");
    const decipher = crypto.createDecipheriv("aes-256-gcm", this.key, this.nonce());
    decipher.setAAD(text(`kare-screen-${this.direction}`));
    decipher.setAuthTag(bytes.subarray(bytes.length - 16));
    let plain: Buffer;
    try {
      plain = Buffer.concat([decipher.update(bytes.subarray(0, bytes.length - 16)), decipher.final()]);
    } catch {
      throw new PeerError("a message failed its check");
    }
    const value = JSON.parse(plain.toString("utf8")) as unknown;
    if (typeof value !== "object" || value === null || Array.isArray(value)) throw new PeerError("not a message");
    return value as Json;
  }
}

/** An open channel between a device and one of its screens. */
export class ScreenLink {
  constructor(
    readonly screen: { id: string; name: string },
    private readonly frames: Frames,
    private readonly out: Sealer,
    private readonly back: Sealer,
  ) {}

  send(value: Json): Promise<void> {
    return this.frames.send({ c: this.out.seal(value) });
  }

  /** The next message within `seconds` (none: no limit); null when the link closed or nothing came.
   * A message that fails its check closes the link. */
  async recv(seconds: number | null = null): Promise<Json | null> {
    let frame: Json;
    try {
      frame = await this.frames.recv(seconds === null ? null : seconds * 1000);
    } catch {
      return null;
    }
    try {
      return this.back.open(frame.c);
    } catch (error) {
      this.close();
      throw error;
    }
  }

  close(): void {
    this.frames.close();
  }
}

// ------------------------------------------------------------------ the device

export interface ScreenHostOptions {
  /** The device's name, shown on the screen when it pairs. */
  name: string;
  relay: string;
  relayToken?: (() => Promise<string | null>) | null;
  storeKey?: Uint8Array | null;
  generation?: StoreGeneration | null;
  /** A screen linked: the host serves it until the link closes. */
  onLink: (link: ScreenLink) => void | Promise<void>;
  /** The paired screens changed. */
  onChange?: () => void;
  /** Its relay connection changed (`relayState`): held, lost, or failed to be made. */
  onRelay?: (state: ScreenRelayState) => void;
}

interface Invite {
  ticket: string;
  secret: string;
  expires: number;
}

/** A screen host's relay connection: held, failed since it last held it, or not made yet. */
export type ScreenRelayState = "connected" | "unreachable" | "connecting";

/**
 * A device's side: its own identity (apart from its agents'), its paired screens, invitations by
 * code, and its relay registration, which tells the relay which screens and tickets may link in.
 */
export class ScreenHost implements RelayHost {
  readonly identity: Identity;
  readonly relay: string;
  readonly relayToken: (() => Promise<string | null>) | null;
  readonly tlsOptions = {};
  private frames: Frames | null = null;
  /** Failed tries since it last held its relay connection. */
  private failures = 0;
  private readonly store: PeerStore;
  private paired: Screen[];
  private invites: Invite[] = [];
  private readonly live = new Map<string, Set<ScreenLink>>();
  private stopped = true;
  private loop: Promise<void> | null = null;
  private wake: (() => void) | null = null;
  private readonly tasks = new Set<Promise<unknown>>();

  constructor(
    folder: string,
    private readonly options: ScreenHostOptions,
  ) {
    this.store = new PeerStore(folder, options.storeKey ?? null, options.generation ?? null);
    [this.identity] = this.store.identity(options.name);
    this.relay = options.relay;
    this.relayToken = options.relayToken ?? null;
    this.paired = this.store.load<Screen[]>("screens", []);
  }

  get id(): string {
    return this.identity.id;
  }

  get connected(): boolean {
    return this.frames !== null;
  }

  /** Its relay connection: held, not reached since it last tried, or not tried yet. */
  get relayState(): ScreenRelayState {
    return this.frames !== null ? "connected" : this.failures > 0 ? "unreachable" : "connecting";
  }

  get relayFrames(): Frames | null {
    return this.frames;
  }

  set relayFrames(frames: Frames | null) {
    // Stopped while it was still connecting: the connection it just made goes at once, so the
    // loop ends and stop() returns.
    if (frames !== null && this.stopped) {
      frames.close();
      return;
    }
    const was = this.relayState;
    this.frames = frames;
    if (frames !== null) this.failures = 0;
    this.toldRelay(was);
  }

  private toldRelay(was: ScreenRelayState): void {
    const now = this.relayState;
    if (now !== was && !this.stopped) this.options.onRelay?.(now);
  }

  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    this.loop = this.hold();
  }

  async stop(): Promise<void> {
    this.stopped = true;
    this.relayFrames?.close();
    this.wake?.();
    for (const links of this.live.values()) for (const link of links) link.close();
    await this.loop;
    await Promise.allSettled([...this.tasks]);
  }

  private async hold(): Promise<void> {
    let wait = 1;
    while (!this.stopped) {
      try {
        await relayRegister(this);
        wait = 1;
      } catch (error) {
        log.debug(`screens: relay connection ended: ${String(error)}`);
        const was = this.relayState;
        this.failures += 1;
        this.toldRelay(was);
      }
      this.relayFrames = null;
      if (this.stopped) return;
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, wait * 1000);
        timer.unref();
        this.wake = () => {
          clearTimeout(timer);
          resolve();
        };
      });
      this.wake = null;
      wait = Math.min(wait * 2, 60);
    }
  }

  /** The screens paired with this device, oldest first. */
  screens(): Screen[] {
    return this.paired.map((s) => ({ ...s }));
  }

  /** A code a screen pairs with, for `SCREEN_INVITE_SECONDS`: shown as a QR code by the host. */
  invite(): string {
    this.forgetExpired();
    if (this.invites.length >= MAX_SCREEN_INVITES) this.invites.shift();
    const invite = {
      ticket: b64(crypto.randomBytes(32)),
      secret: b64(crypto.randomBytes(32)),
      expires: now() + SCREEN_INVITE_SECONDS,
    };
    this.invites.push(invite);
    this.pushTokens();
    return screenCode({ n: this.options.name, id: this.id, r: this.relay, t: invite.ticket, s: invite.secret });
  }

  /** Unpair a screen: it can't link again, and its open links close. */
  remove(id: string): boolean {
    const before = this.paired.length;
    this.paired = this.paired.filter((s) => s.id !== id);
    if (this.paired.length === before) return false;
    this.store.save("screens", this.paired);
    for (const link of this.live.get(id) ?? []) link.close();
    this.live.delete(id);
    this.pushTokens();
    this.options.onChange?.();
    return true;
  }

  private forgetExpired(): void {
    const t = now();
    this.invites = this.invites.filter((i) => i.expires > t);
  }

  // RelayHost: a screen host takes no mail and gives out no delivery tokens.
  relayAccess(): Promise<string | null> {
    return this.relayToken ? this.relayToken() : Promise.resolve(null);
  }

  rotateTokens(): string[] {
    return [];
  }

  pushTokens(): void {
    if (this.relayFrames === null) return;
    this.forgetExpired();
    const frames = this.relayFrames;
    this.spawn(frames.send({ type: "tokens", tokens: [] }));
    this.spawn(
      frames.send({
        type: "callers",
        ids: this.paired.map((s) => s.id),
        tickets: this.invites.map((i) => b64(crypto.createHash("sha256").update(unb64(i.ticket)).digest())),
      }),
    );
  }

  receiveMail(): Promise<void> {
    return Promise.resolve();
  }

  handleSocket(): Promise<void> {
    return Promise.resolve();
  }

  /** A relayed link a screen opened: the raw bytes, no TLS (a browser can't speak it there). */
  async handleLink(stream: Duplex): Promise<void> {
    const frames = new Frames(stream);
    let link: ScreenLink;
    try {
      link = await this.welcome(frames);
    } catch (error) {
      log.debug(`screens: a link was refused: ${String(error)}`);
      frames.close();
      return;
    }
    const links = this.live.get(link.screen.id) ?? new Set();
    links.add(link);
    this.live.set(link.screen.id, links);
    try {
      await this.options.onLink(link);
    } finally {
      link.close();
      links.delete(link);
    }
  }

  spawn(promise: Promise<unknown>): void {
    const task = promise.catch((error: unknown) => log.debug(`screens: ${String(error)}`));
    this.tasks.add(task);
    void task.finally(() => this.tasks.delete(task));
  }

  private async welcome(frames: Frames): Promise<ScreenLink> {
    const hello = await frames.recv(HANDSHAKE_MS, 16 * 1024);
    if (hello.type !== "screen_hello") throw new PeerError("not a screen");
    const key = keyBytes(hello.key);
    const screenId = String(hello.id);
    if (peerId(key) !== screenId) throw new PeerError("the screen's id is not its key's");
    const screenEph = String(hello.eph);
    keyBytes(screenEph);
    let known = this.paired.find((s) => s.id === screenId);
    let invite: Invite | undefined;
    if (!known) {
      this.forgetExpired();
      const proof = typeof hello.pair === "string" ? hello.pair : "";
      invite = this.invites.find((i) => same(screenPairProof(unb64(i.secret), this.id, screenId, screenEph), proof));
      if (!invite) {
        await frames.send({ type: "error", error: "not paired" });
        throw new PeerError("not paired");
      }
    } else if (known.key !== b64(key)) throw new PeerError("a paired screen's key changed");
    const mine = x25519();
    const shared = agree(mine.privateKey, screenEph);
    await frames.send({
      type: "screen_welcome",
      id: this.id,
      key: b64(this.identity.publicKey),
      eph: mine.public,
      sig: b64(this.identity.sign(deviceSignedText(this.id, screenId, screenEph, mine.public))),
    });
    const auth = await frames.recv(HANDSHAKE_MS, 16 * 1024);
    if (
      auth.type !== "screen_auth" ||
      typeof auth.sig !== "string" ||
      !verify(key, unb64(auth.sig), screenSignedText(this.id, screenId, screenEph, mine.public))
    )
      throw new PeerError("the screen did not prove its key");
    if (invite) {
      // Only now, with the key proved: the code works once.
      this.invites = this.invites.filter((i) => i !== invite);
      if (this.paired.length >= MAX_SCREENS) this.paired.shift();
      known = {
        id: screenId,
        key: b64(key),
        name: oneLine(String(hello.name ?? ""), 64) || "A screen",
        paired_at: now(),
      };
      this.paired.push(known);
      this.store.save("screens", this.paired);
      this.pushTokens();
      this.options.onChange?.();
    }
    const [toDevice, toScreen] = screenKeys(shared, screenEph, mine.public);
    const link = new ScreenLink(
      { id: known!.id, name: known!.name },
      frames,
      new Sealer(toScreen, "d2s"),
      new Sealer(toDevice, "s2d"),
    );
    await link.send({ t: "welcome", name: this.options.name, paired: Boolean(invite) });
    return link;
  }
}

// ------------------------------------------------------------------ a screen (Node)

/**
 * A screen's side, for Node (tests, tools): link to the device a code or an earlier pairing names.
 * A page does the same with WebCrypto.
 */
export async function linkScreen(
  me: Identity,
  to: { code: ScreenCode } | { id: string; relay: string },
  name = "A screen",
): Promise<{ link: ScreenLink; welcome: Json }> {
  const deviceId = "code" in to ? to.code.id : to.id;
  const relay = "code" in to ? to.code.r : to.relay;
  const [frames] = await relayHello(me, relay, {
    type: "connect",
    to: deviceId,
    ...("code" in to ? { ticket: to.code.t } : {}),
  });
  const stream = frames.detach();
  const channel = new Frames(stream);
  try {
    const mine = x25519();
    await channel.send({
      type: "screen_hello",
      id: me.id,
      key: b64(me.publicKey),
      eph: mine.public,
      name,
      ...("code" in to ? { pair: screenPairProof(unb64(to.code.s), deviceId, me.id, mine.public) } : {}),
    });
    const welcome = await channel.recv(HANDSHAKE_MS);
    if (welcome.type !== "screen_welcome") throw new PeerError(String(welcome.error ?? "refused"));
    const deviceKey = keyBytes(welcome.key);
    if (welcome.id !== deviceId || peerId(deviceKey) !== deviceId) throw new PeerError("not the device the code names");
    const theirs = String(welcome.eph);
    if (
      typeof welcome.sig !== "string" ||
      !verify(deviceKey, unb64(welcome.sig), deviceSignedText(deviceId, me.id, mine.public, theirs))
    )
      throw new PeerError("the device did not prove its key");
    const shared = agree(mine.privateKey, theirs);
    await channel.send({
      type: "screen_auth",
      sig: b64(me.sign(screenSignedText(deviceId, me.id, mine.public, theirs))),
    });
    const [toDevice, toScreen] = screenKeys(shared, mine.public, theirs);
    const link = new ScreenLink(
      { id: deviceId, name: "" },
      channel,
      new Sealer(toDevice, "s2d"),
      new Sealer(toScreen, "d2s"),
    );
    const first = await link.recv(HANDSHAKE_MS / 1000);
    if (!first || first.t !== "welcome") throw new PeerError("the device did not welcome the screen");
    return { link, welcome: first };
  } catch (error) {
    channel.close();
    throw error;
  }
}
