// Finding paired devices on the local network with DNS-SD over mDNS (PEERS.md §9).
// Each device announces `_kare-peer._tcp` under a random name with one TXT value, a
// tag from its discovery secret and the hour. While a device is visible it also announces
// `_kare-pair._tcp` with its name and id, so nearby devices can list it and ask to pair
// (PEERS.md §5.1). Needs the optional `multicast-dns` package.

import crypto from "node:crypto";
import { isIPv4 } from "node:net";

import { log } from "../log.js";
import { type Identity, oneLine, unb64 } from "./identity.js";
import { connect, startTlsClient } from "./wire.js";

export const SERVICE = "_kare-peer._tcp.local";
export const PAIR_SERVICE = "_kare-pair._tcp.local";
export const MAX_FOUND = 64;
/** A listing drops out this long after its last announcement unless refreshed. */
export const FOUND_SECONDS = 600;

/** The IPv4 addresses among a node's `host:port` ones; a host name isn't announced. */
export function announcedAddresses(addresses: readonly string[]): string[] {
  const found = addresses
    .map((a) => a.slice(0, a.lastIndexOf(":")))
    .filter((ip) => isIPv4(ip) && !ip.startsWith("127."));
  return found.length ? found : ["127.0.0.1"];
}

export function tag(secret: Uint8Array, hour?: number): string {
  const h = hour ?? Math.floor(Date.now() / 3_600_000);
  return crypto.createHmac("sha256", secret).update(`kare-discovery-v1\n${h}`).digest("hex").slice(0, 32);
}

export function recognise(peers: Record<string, { id: string; discovery?: string }>, value: string): string | null {
  const hour = Math.floor(Date.now() / 3_600_000);
  for (const peer of Object.values(peers)) {
    if (!peer.discovery) continue;
    const secret = unb64(peer.discovery);
    if (value === tag(secret, hour) || value === tag(secret, hour - 1)) return peer.id;
  }
  return null;
}

/** A device announcing it can be paired with; `until` is in Unix seconds. */
export interface Nearby {
  id: string;
  name: string;
  addresses: string[];
  until: number;
}

interface DiscoveryNode {
  identity: Identity;
  visibleUntil: number;
  found: Record<string, Nearby>;
  addresses: string[];
  discoveryKey: Buffer;
  peers: Record<string, { id: string; discovery?: string; addresses?: string[] }>;
  setAddresses(peer: string, addresses: string[]): void;
  wake(): void;
}

interface Answer {
  name: string;
  type: string;
  ttl?: number;
  data: unknown;
}

interface Mdns {
  on(
    event: "query" | "response",
    listener: (packet: { questions?: Answer[]; answers?: Answer[]; additionals?: Answer[] }) => void,
  ): void;
  on(event: "error", listener: (error: Error) => void): void;
  query(questions: { name: string; type: string }[], callback?: (error?: Error | null) => void): void;
  respond(
    packet: { answers: Answer[]; additionals?: Answer[] },
    rinfo?: null,
    callback?: (error?: Error | null) => void,
  ): void;
  destroy(callback?: () => void): void;
}

const bare = (name: unknown) => String(name).toLowerCase().replace(/\.$/, "");

// Anyone on the network can send packets: bound what they can make this device hold or ask.
const MAX_TRACKED = 256;
const UNRESOLVED_MS = 10_000;
const MAX_QUESTIONS = 32;
const MAX_RECORDS = 64;

function txtStrings(data: unknown): string[] {
  return (Array.isArray(data) ? data : [data])
    .slice(0, 16)
    .map((item) => (Buffer.isBuffer(item) ? item.toString() : String(item)));
}

function txtField(txt: string[], key: string): string {
  return txt.find((text) => text.startsWith(`${key}=`))?.slice(key.length + 1) ?? "";
}

interface Pending {
  seen: number;
  port?: number;
  target?: string;
  txt?: string[];
}

export class Discovery {
  /** The last send failed; cleared by the next one that goes out. */
  blocked: string | null = null;
  private mdns: Mdns | null = null;
  // macOS refuses multicast with EHOSTUNREACH when the app lacks Local Network permission;
  // without this, discovery just finds no one.
  private sent = (error?: Error | null): void => {
    if (!error) {
      this.blocked = null;
      return;
    }
    const code = (error as NodeJS.ErrnoException).code ?? String(error);
    if (this.blocked === code) return;
    this.blocked = code;
    const hint =
      code === "EHOSTUNREACH" && process.platform === "darwin"
        ? " (on macOS: allow Local Network access for this app in Privacy & Security)"
        : "";
    log.warn(`peers: discovery can't send multicast: ${code}${hint}`);
  };
  private instance = "";
  private target = "";
  private port = 0;
  private timers: NodeJS.Timeout[] = [];
  private browsing: NodeJS.Timeout | null = null;
  private known = new Map<string, Pending>();
  private pairInstance = "";
  private pairUntil = 0;
  private pairPending = new Map<string, Pending>();
  private names = new Map<string, string>();
  private hosts = new Map<string, { seen: number; ips: string[] }>();

  constructor(private readonly node: DiscoveryNode) {}

  async start(port: number): Promise<void> {
    let create: (options?: object) => Mdns;
    try {
      const module = (await import("multicast-dns")) as unknown as { default: (options?: object) => Mdns };
      create = module.default;
    } catch {
      throw new Error("discovery needs the optional 'multicast-dns' package: npm install multicast-dns");
    }
    this.port = port;
    this.mdns = create();
    this.mdns.on("query", (packet) => this.guarded(() => this.onQuery(packet)));
    this.mdns.on("response", (packet) => this.guarded(() => this.onResponse(packet)));
    this.mdns.on("error", (error) => log.warn(`peers: discovery: ${String(error)}`));
    this.rename();
    this.announce();
    this.browse(1000);
    const toHour = 3_600_000 - (Date.now() % 3_600_000) + 1000;
    this.timers.push(
      setTimeout(() => {
        this.rename();
        this.announce();
        this.timers.push(setInterval(() => (this.rename(), this.announce()), 3_600_000).unref());
      }, toHour).unref(),
    );
  }

  private rename(): void {
    const name = crypto.randomBytes(8).toString("hex");
    this.instance = `${name}.${SERVICE}`;
    this.target = `${name}.local`;
  }

  private ips(): string[] {
    return announcedAddresses(this.node.addresses);
  }

  private hosted(): Answer[] {
    return this.ips().map((ip) => ({ name: this.target, type: "A", ttl: 120, data: ip }));
  }

  private visible(): boolean {
    return this.pairInstance !== "" && Date.now() / 1000 < this.pairUntil;
  }

  private pairRecords(): Answer[] {
    const name = [...this.node.identity.name].slice(0, 64).join("");
    return [
      { name: PAIR_SERVICE, type: "PTR", ttl: 120, data: this.pairInstance },
      { name: this.pairInstance, type: "SRV", ttl: 120, data: { port: this.port, target: this.target } },
      {
        name: this.pairInstance,
        type: "TXT",
        ttl: 120,
        data: [Buffer.from(`n=${name}`), Buffer.from(`id=${this.node.identity.id}`)],
      },
    ];
  }

  private records(): { answers: Answer[]; additionals: Answer[] } {
    const pair = this.visible() ? this.pairRecords() : [];
    return {
      answers: [{ name: SERVICE, type: "PTR", ttl: 120, data: this.instance }, ...pair.slice(0, 1)],
      additionals: [
        { name: this.instance, type: "SRV", ttl: 120, data: { port: this.port, target: this.target } },
        { name: this.instance, type: "TXT", ttl: 120, data: [Buffer.from(`t=${tag(this.node.discoveryKey)}`)] },
        ...pair.slice(1),
        ...this.hosted(),
      ],
    };
  }

  private announce(): void {
    const { answers, additionals } = this.records();
    this.mdns?.respond({ answers: [...answers, ...additionals] }, null, this.sent);
  }

  /** Announce `_kare-pair._tcp` until `until` (Unix seconds), under a new name; a time
   * already past withdraws it. */
  setVisible(until: number): void {
    if (this.pairInstance) {
      const goodbye = this.pairRecords().map((r) => ({ ...r, ttl: 0 }));
      this.mdns?.respond({ answers: goodbye }, null, this.sent);
      this.pairInstance = "";
    }
    if (until <= Date.now() / 1000) return;
    this.pairInstance = `${crypto.randomBytes(8).toString("hex")}.${PAIR_SERVICE}`;
    this.pairUntil = until;
    const instance = this.pairInstance;
    const send = () => {
      if (this.pairInstance === instance && this.visible())
        this.mdns?.respond({ answers: [...this.pairRecords(), ...this.hosted()] }, null, this.sent);
    };
    send();
    // mDNS announces twice, a second apart, in case the first is lost.
    this.timers.push(setTimeout(send, 1000).unref());
  }

  /** Query now, then again after 1, 2, 4 … seconds, at most every minute. */
  private browse(next: number): void {
    this.mdns?.query(
      [
        { name: SERVICE, type: "PTR" },
        { name: PAIR_SERVICE, type: "PTR" },
      ],
      this.sent,
    );
    this.browsing = setTimeout(() => this.browse(Math.min(next * 2, 60_000)), next).unref();
  }

  private guarded(handle: () => void): void {
    try {
      handle();
    } catch (error) {
      log.debug(`peers: discovery dropped a packet: ${String(error)}`);
    }
  }

  private onQuery(packet: { questions?: Answer[] }): void {
    const questions = Array.isArray(packet.questions) ? packet.questions.slice(0, MAX_QUESTIONS) : [];
    const names = new Set(questions.map((q) => bare(q.name)));
    const ours = [SERVICE, this.instance, this.target, ...(this.visible() ? [PAIR_SERVICE, this.pairInstance] : [])];
    if (ours.some((n) => names.has(bare(n)))) this.mdns?.respond(this.records(), null, this.sent);
  }

  private onResponse(packet: { answers?: Answer[]; additionals?: Answer[] }): void {
    const list = (v: unknown) => (Array.isArray(v) ? (v as Answer[]) : []);
    const records = [...list(packet.answers), ...list(packet.additionals)].slice(0, MAX_RECORDS);
    const t = Date.now();
    for (const pending of [this.known, this.pairPending])
      for (const [name, info] of pending) if (t - info.seen > UNRESOLVED_MS) pending.delete(name);
    for (const [name, host] of this.hosts) if (t - host.seen > UNRESOLVED_MS) this.hosts.delete(name);
    for (const r of records) {
      const name = bare(r.name);
      if (r.type === "PTR" && name === SERVICE) {
        const instance = bare(r.data);
        if (instance !== bare(this.instance) && !this.known.has(instance) && this.known.size < MAX_TRACKED) {
          this.known.set(instance, { seen: t });
        }
      } else if (r.type === "PTR" && name === PAIR_SERVICE) {
        const instance = bare(r.data);
        if (instance === bare(this.pairInstance)) continue;
        if (r.ttl === 0) {
          this.withdraw(instance);
        } else if (!this.pairPending.has(instance) && this.pairPending.size < MAX_TRACKED) {
          this.pairPending.set(instance, { seen: t });
        }
      } else if (r.type === "SRV" && (this.known.has(name) || this.pairPending.has(name))) {
        const srv = (r.data ?? {}) as { port?: unknown; target?: unknown };
        const port = Number(srv.port);
        if (Number.isInteger(port) && port > 0 && port < 65536) {
          Object.assign((this.known.get(name) ?? this.pairPending.get(name))!, { port, target: bare(srv.target) });
        }
      } else if (r.type === "TXT" && (this.known.has(name) || this.pairPending.has(name))) {
        (this.known.get(name) ?? this.pairPending.get(name))!.txt = txtStrings(r.data);
      } else if (r.type === "A" && typeof r.data === "string") {
        const host = this.hosts.get(name);
        if (host) host.ips = [...new Set([r.data, ...host.ips])].slice(0, 4);
        else if (this.hosts.size < MAX_TRACKED) this.hosts.set(name, { seen: t, ips: [r.data] });
      }
    }
    const wanted: { name: string; type: string }[] = [];
    for (const [instance, info, ips] of this.resolved(this.pairPending, wanted)) this.list(instance, info, ips);
    for (const [, info, ips] of this.resolved(this.known, wanted)) {
      const peer = recognise(this.node.peers, txtField(info.txt!, "t"));
      if (peer !== null) {
        this.confirm(
          peer,
          ips.map((ip) => `${ip}:${info.port}`),
        ).catch((error) => log.debug(`peers: discovery probe failed: ${String(error)}`));
      }
    }
    if (wanted.length) this.mdns?.query(wanted.slice(0, MAX_QUESTIONS), this.sent);
  }

  /** Entries whose service, text and address have all arrived; they leave `pending`. The
   * others ask for what they lack in `wanted`. */
  private resolved(pending: Map<string, Pending>, wanted: { name: string; type: string }[]) {
    const done: [string, Pending, string[]][] = [];
    for (const [instance, info] of pending) {
      if (info.port === undefined || info.txt === undefined) {
        wanted.push({ name: instance, type: "SRV" }, { name: instance, type: "TXT" });
        continue;
      }
      const ips = this.hosts.get(info.target ?? "")?.ips;
      if (!ips) {
        wanted.push({ name: info.target!, type: "A" });
        continue;
      }
      pending.delete(instance);
      done.push([instance, info, ips]);
    }
    return done;
  }

  private list(instance: string, info: Pending, ips: string[]): void {
    const txt = info.txt!;
    const id = txtField(txt, "id");
    if (!/^[0-9a-f]{64}$/.test(id)) return;
    const found = this.node.found;
    const t = Date.now() / 1000;
    for (const [other, d] of Object.entries(found)) if (d.until <= t) delete found[other];
    const listed = Object.values(found);
    if (!(id in found) && listed.length >= MAX_FOUND) {
      delete found[listed.reduce((a, b) => (b.until < a.until ? b : a)).id];
    }
    // One name per device, so a stale name's withdrawal can't drop a newer announcement.
    for (const [other, theirs] of this.names) if (theirs === id || !(theirs in found)) this.names.delete(other);
    this.names.set(instance, id);
    found[id] = {
      id,
      name: oneLine(txtField(txt, "n"), 64) || id.slice(0, 12),
      addresses: ips.slice(0, 4).map((ip) => `${ip}:${info.port}`),
      until: t + FOUND_SECONDS,
    };
  }

  private withdraw(instance: string): void {
    this.pairPending.delete(instance);
    const gone = this.names.get(instance);
    if (gone === undefined) return;
    this.names.delete(instance);
    delete this.node.found[gone];
  }

  /** The tag is broadcast and can be replayed: keep an address only once the device
   * there proves the pinned key. Known addresses are never evicted. */
  private async confirm(peer: string, candidates: string[]): Promise<void> {
    const known = this.node.peers[peer]?.addresses ?? [];
    const found: string[] = [];
    for (const candidate of candidates) {
      if (known.includes(candidate)) continue;
      try {
        (await connect(this.node.identity, candidate, peer, (a) => startTlsClient({ address: a }, 5000))).close();
        found.push(candidate);
      } catch {
        continue;
      }
    }
    if (found.length) {
      this.node.setAddresses(peer, [...found, ...(this.node.peers[peer]?.addresses ?? [])].slice(0, 16));
      this.node.wake();
    }
  }

  async stop(): Promise<void> {
    for (const timer of [...this.timers, ...(this.browsing ? [this.browsing] : [])]) clearTimeout(timer);
    if (this.mdns) {
      const { answers, additionals } = this.records();
      this.mdns.respond({ answers: [...answers, ...additionals].map((r) => ({ ...r, ttl: 0 })) }, null, this.sent);
      await new Promise<void>((resolve) => this.mdns!.destroy(() => resolve()));
    }
  }
}
