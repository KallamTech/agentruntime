import { createHash } from "node:crypto";
import { mkdtemp, readdir, readFile, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateRawSync } from "node:zlib";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  type Artifact,
  ArtifactError,
  ARTIFACTS,
  defaultDir,
  download,
  fetchArtifacts,
  load,
  crc32,
  script,
  SCRIPTS,
  unpacked,
  unzip,
} from "../src/code/artifacts.js";

const DATA = new TextEncoder().encode("\0asm fake interpreter");
const FAKE: Artifact = {
  name: "fake",
  file: "fake.wasm",
  url: "https://example.test/fake.wasm",
  sha256: createHash("sha256").update(DATA).digest("hex"),
  size: DATA.length,
};
const REPO = fileURLToPath(new URL("../..", import.meta.url));
const tmp = (): Promise<string> => mkdtemp(join(tmpdir(), "agentruntime-code-"));
const bytes = (...values: number[]): Uint8Array => Uint8Array.from(values);

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("load", () => {
  it("returns the pinned bytes", async () => {
    const dir = await tmp();
    await writeFile(join(dir, FAKE.file), DATA);

    expect(new Uint8Array(await load(FAKE, dir))).toEqual(DATA);
  });

  it("says how to get a missing file", async () => {
    await expect(load(FAKE, await tmp())).rejects.toThrow(/is missing. Run `agentruntime-code fetch`/);
  });

  it("passes other read errors on", async () => {
    const dir = await tmp();

    await expect(load({ ...FAKE, file: "." }, dir)).rejects.toThrow(/EISDIR/);
  });

  it.each([[[...DATA, 120]], [[...DATA.slice(0, -1), 33]], [[]]])("refuses any other file", async (data) => {
    const dir = await tmp();
    await writeFile(join(dir, FAKE.file), bytes(...data));

    await expect(load(FAKE, dir)).rejects.toThrow(ArtifactError);
    await expect(load(FAKE, dir)).rejects.toThrow("is not the pinned build");
  });
});

describe("fetchArtifacts", () => {
  it("downloads what is missing", async () => {
    const dir = join(await tmp(), "new");
    const asked: unknown[] = [];

    const paths = await fetchArtifacts(dir, [FAKE], async (url, limit) => {
      asked.push([url, limit]);
      return DATA;
    });

    expect(paths).toEqual([join(dir, FAKE.file)]);
    expect(new Uint8Array(await readFile(paths[0] as string))).toEqual(DATA);
    expect(asked).toEqual([[FAKE.url, FAKE.size]]);
    expect(await readdir(dir)).toEqual([FAKE.file]);
  });

  it("keeps a good file", async () => {
    const dir = await tmp();
    await writeFile(join(dir, FAKE.file), DATA);

    const paths = await fetchArtifacts(dir, [FAKE], async () => {
      throw new Error("downloaded");
    });

    expect(paths).toHaveLength(1);
  });

  it("refuses a bad file already there", async () => {
    const dir = await tmp();
    await writeFile(join(dir, FAKE.file), "tampered");

    await expect(fetchArtifacts(dir, [FAKE], async () => DATA)).rejects.toThrow(ArtifactError);
    expect(await readFile(join(dir, FAKE.file), "utf8")).toBe("tampered");
  });

  it("does not save a download that is not the pin", async () => {
    const dir = await tmp();

    await expect(fetchArtifacts(dir, [FAKE], async () => bytes(...DATA, 120))).rejects.toThrow(ArtifactError);
    expect(await readdir(dir)).toEqual([]);
  });

  it("leaves nothing behind when the write fails", async () => {
    const dir = await tmp();

    await expect(fetchArtifacts(dir, [{ ...FAKE, file: "missing-dir/fake.wasm" }], async () => DATA)).rejects.toThrow(
      /ENOENT/,
    );
    expect(await readdir(dir)).toEqual([]);
  });

  it("uses the default directory", async () => {
    const dir = await tmp();
    vi.stubEnv("AGENTRUNTIME_CODE_DIR", dir);

    expect(await fetchArtifacts(undefined, [FAKE], async () => DATA)).toEqual([join(dir, FAKE.file)]);
  });
});

describe("download", () => {
  const asked: string[] = [];

  function respond(...responses: Record<string, unknown>[]): void {
    asked.length = 0;
    vi.stubGlobal("fetch", async (url: string) => {
      asked.push(url);
      return { headers: new Headers(), ...responses[Math.min(asked.length, responses.length) - 1] };
    });
  }

  const redirect = (location: string): Record<string, unknown> => ({
    ok: false,
    status: 302,
    headers: new Headers({ location }),
    body: null,
  });

  async function* chunks(...sizes: number[]): AsyncGenerator<Uint8Array> {
    for (const size of sizes) yield new Uint8Array(size).fill(120);
  }

  it("refuses anything but https", async () => {
    await expect(download("http://example.test/x.wasm", 10)).rejects.toThrow("https");
  });

  it("reads no more than the size and one byte", async () => {
    respond({ ok: true, status: 200, body: chunks(8, 8, 8) });

    expect(await download("https://example.test/x.wasm", 10)).toHaveLength(11);
  });

  it("follows redirects that stay on https", async () => {
    respond(redirect("https://cdn.example.test/a"), redirect("/b"), { ok: true, status: 200, body: chunks(4) });

    expect(await download("https://example.test/x.wasm", 10)).toHaveLength(4);
    expect(asked).toEqual(["https://example.test/x.wasm", "https://cdn.example.test/a", "https://cdn.example.test/b"]);
  });

  it("refuses a redirect off https", async () => {
    respond(redirect("http://example.test/x.wasm"));

    await expect(download("https://example.test/x.wasm", 10)).rejects.toThrow(
      "anything but https: http://example.test/x.wasm",
    );
    expect(asked).toHaveLength(1);
  });

  it("gives up on endless redirects", async () => {
    respond(redirect("https://example.test/again"));

    await expect(download("https://example.test/x.wasm", 10)).rejects.toThrow("too many redirects");
    expect(asked).toHaveLength(6);
  });

  it("reads a whole short body", async () => {
    respond({ ok: true, status: 200, body: chunks(4, 3) });

    expect(await download("https://example.test/x.wasm", 10)).toHaveLength(7);
  });

  it.each([
    { ok: false, status: 404, body: chunks(1) },
    { ok: true, status: 204, body: null },
  ])("fails on a response without the file", async (response) => {
    respond(response);

    await expect(download("https://example.test/x.wasm", 10)).rejects.toThrow(`HTTP ${response.status}`);
  });
});

interface Member {
  name: string;
  data: Uint8Array;
  method?: number;
  packed?: Uint8Array;
  size?: number;
  crc?: number;
  flags?: number;
}

/** A zip archive of `members`, written by hand: stored unless `method` is 8. */
function zip(members: Member[], comment = "", counted = members.length): Buffer {
  const locals: Buffer[] = [];
  const central: Buffer[] = [];
  let at = 0;
  for (const member of members) {
    const name = Buffer.from(member.name, "utf8");
    const method = member.method ?? 0;
    const packed = Buffer.from(member.packed ?? (method === 8 ? deflateRawSync(member.data) : member.data));
    const local = Buffer.alloc(30 + 4);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(method, 8);
    local.writeUInt16LE(name.length, 26);
    local.writeUInt16LE(4, 28);
    const entry = Buffer.alloc(46 + 2);
    entry.writeUInt32LE(0x02014b50, 0);
    entry.writeUInt16LE(member.flags ?? 0, 8);
    entry.writeUInt16LE(method, 10);
    entry.writeUInt32LE(member.crc ?? crc32(member.data), 16);
    entry.writeUInt32LE(packed.length, 20);
    entry.writeUInt32LE(member.size ?? member.data.length, 24);
    entry.writeUInt16LE(name.length, 28);
    entry.writeUInt16LE(2, 30);
    entry.writeUInt32LE(at, 42);
    locals.push(local.subarray(0, 30), name, local.subarray(30), packed);
    central.push(entry.subarray(0, 46), name, entry.subarray(46));
    at += 34 + name.length + packed.length;
  }
  const directory = Buffer.concat(central);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(counted, 10);
  end.writeUInt32LE(directory.length, 12);
  end.writeUInt32LE(at, 16);
  end.writeUInt16LE(comment.length, 20);
  return Buffer.concat([...locals, directory, end, Buffer.from(comment)]);
}

function brokenDirectory(): Buffer {
  const archive = zip([{ name: "a", data: new Uint8Array(4) }]);
  archive.writeUInt32LE(0, archive.readUInt32LE(archive.length - 22 + 16));
  return archive;
}

describe("unzip", () => {
  const text = (value: string): Uint8Array => new TextEncoder().encode(value);
  const all = (): boolean => true;
  const MEMBERS: Member[] = [
    { name: "python.wasm", data: text("\0asm interpreter") },
    { name: "LICENSE", data: text("terms") },
    { name: "lib/", data: new Uint8Array() },
    { name: "lib/python/os.py", data: text("import sys\n".repeat(50)), method: 8 },
    { name: "lib/python/empty/", data: new Uint8Array() },
    { name: "lib/python/é.txt", data: text("as is") },
  ];

  it("reads stored and deflated members by name", () => {
    const members = unzip(zip(MEMBERS, "a comment"), all);

    expect([...members.keys()]).toEqual(MEMBERS.map((member) => member.name));
    expect(Buffer.from(members.get("lib/python/os.py") as Uint8Array).toString()).toBe("import sys\n".repeat(50));
    expect(new Uint8Array(members.get("lib/python/é.txt") as Uint8Array)).toEqual(text("as is"));
    expect(members.get("lib/")).toHaveLength(0);
  });

  it("reads only the members asked for", () => {
    expect([...unzip(zip(MEMBERS), (name) => name === "LICENSE").keys()]).toEqual(["LICENSE"]);
  });

  it("reads an archive held in a larger buffer", () => {
    const archive = zip(MEMBERS);
    const held = new Uint8Array(archive.length + 8);
    held.set(archive, 8);

    expect(unzip(held.subarray(8), all).size).toBe(MEMBERS.length);
  });

  it.each([
    ["nothing", Buffer.alloc(0)],
    ["something else", Buffer.from("this is not an archive at all, just text")],
    ["a cut-off archive", zip(MEMBERS).subarray(0, 60)],
    ["a directory that isn't one", brokenDirectory()],
  ])("refuses %s", (_name, data) => {
    expect(() => unzip(data, all)).toThrow(ArtifactError);
  });

  it("refuses a directory entry that points nowhere", () => {
    const archive = zip([{ name: "a", data: text("x") }]);
    archive.writeUInt32LE(0xffffff, archive.length - 22 - 47 + 42);

    expect(() => unzip(archive, all)).toThrow("not a zip archive");
  });

  it("refuses a member whose header is not one", () => {
    const archive = zip([{ name: "a", data: text("x") }]);
    archive.writeUInt32LE(0, 0);

    expect(() => unzip(archive, all)).toThrow("not a zip archive");
  });

  it("refuses a member that runs past the end", () => {
    const archive = zip([{ name: "a", data: text("x") }]);
    archive.writeUInt32LE(0xffff, archive.length - 22 - 49 + 20);

    expect(() => unzip(archive, all)).toThrow("not a zip archive");
  });

  it("checks each member against its CRC", () => {
    expect(crc32(text("123456789"))).toBe(0xcbf43926);
    expect(() => unzip(zip([{ name: "a", data: text("tampered"), crc: 1 }]), all)).toThrow("not a zip archive");
  });

  it("refuses an encrypted member, unless it isn't asked for", () => {
    const archive = zip([
      { name: "a", data: text("x"), flags: 1 },
      { name: "b", data: text("y") },
    ]);

    expect(() => unzip(archive, all)).toThrow("a: encrypted");
    expect([...unzip(archive, (name) => name === "b").keys()]).toEqual(["b"]);
  });

  it.each([1, 3])("refuses an archive whose end record counts %d entries of 2", (counted) => {
    const members = [
      { name: "a", data: text("x") },
      { name: "b", data: text("y") },
    ];

    expect(() => unzip(zip(members, "", counted), all)).toThrow("not a zip archive");
  });

  it("refuses deflated bytes that aren't", () => {
    const broken = { name: "a", data: text("abc"), method: 8, packed: Uint8Array.from([255, 255, 255, 255]) };

    expect(() => unzip(zip([broken]), all)).toThrow(ArtifactError);
  });

  it("refuses a compression it doesn't read", () => {
    expect(() => unzip(zip([{ name: "a", data: text("x"), method: 12 }]), all)).toThrow("a: unsupported compression");
  });

  it("refuses a member that is not the size it says", () => {
    expect(() => unzip(zip([{ name: "a", data: text("abc"), size: 2 }]), all)).toThrow("not a zip archive");
    expect(() => unzip(zip([{ name: "a", data: text("abc".repeat(40)), method: 8, size: 500 }]), all)).toThrow(
      "not a zip archive",
    );
  });

  it("stops a member that inflates past the size it says", () => {
    const bomb = { name: "a", data: new Uint8Array(1 << 20), method: 8, size: 16 };

    expect(() => unzip(zip([bomb]), all)).toThrow();
  });

  describe("unpacked", () => {
    const packed = (fields: Partial<Artifact>): Artifact => ({
      ...FAKE,
      file: "p.zip",
      wasm: "python.wasm",
      ...fields,
    });

    it("takes a plain artifact as its own interpreter", () => {
      expect(unpacked(FAKE, DATA)).toEqual({ wasm: DATA, files: {} });
    });

    it("gives an archive's interpreter and its library", () => {
      const { wasm, files } = unpacked(packed({ library: ["lib/", "lib/"] }), zip(MEMBERS));

      expect(new Uint8Array(wasm)).toEqual(text("\0asm interpreter"));
      expect(Object.keys(files)).toEqual(["lib/python/os.py", "lib/python/empty/", "lib/python/é.txt"]);
      expect(files["lib/python/empty/"]).toHaveLength(0);
    });

    it("mounts the library elsewhere, or leaves it out", () => {
      const moved = unpacked(packed({ library: ["lib/python/", "usr/"] }), zip(MEMBERS));

      expect(Object.keys(moved.files).sort()).toEqual(["usr/empty/", "usr/os.py", "usr/é.txt"]);
      expect(unpacked(packed({}), zip(MEMBERS)).files).toEqual({});
    });

    it("refuses an archive without its interpreter", () => {
      expect(() => unpacked(packed({ wasm: "missing.wasm" }), zip(MEMBERS))).toThrow("holds no missing.wasm");
    });
  });
});

describe("defaultDir", () => {
  it("is named by the environment", () => {
    vi.stubEnv("AGENTRUNTIME_CODE_DIR", "/somewhere");

    expect(defaultDir()).toBe("/somewhere");
  });

  it("is the user cache otherwise", () => {
    vi.stubEnv("AGENTRUNTIME_CODE_DIR", "");

    expect(defaultDir()).toBe(join(homedir(), ".cache", "agentruntime", "code"));
  });
});

describe("pins", () => {
  it("pins https downloads", () => {
    for (const artifact of ARTIFACTS) {
      expect(artifact.url.startsWith("https://github.com/")).toBe(true);
      expect(artifact.sha256).toHaveLength(64);
      expect(artifact.size).toBeGreaterThan(0);
    }
  });

  it("matches the Python package's pins", async () => {
    const python = await readFile(join(REPO, "python/src/agentruntime/code/artifacts.py"), "utf8");

    for (const artifact of ARTIFACTS) {
      for (const value of [artifact.file, artifact.sha256, String(artifact.size)]) expect(python).toContain(value);
    }
    for (const digest of Object.values(SCRIPTS)) expect(python).toContain(digest);
  });

  it.each([
    ["prelude.js", "prelude.js"],
    ["ts_strip.js", "ts-strip.js"],
  ])("packages the built %s", async (name, source) => {
    const built = await readFile(join(REPO, "sandbox", source), "utf8");

    expect(createHash("sha256").update(built).digest("hex")).toBe(SCRIPTS[name]);
    expect(script(name)).toBe(built);
  });

  it("refuses a changed or unknown script", () => {
    const pinned = SCRIPTS["prelude.js"] as string;
    SCRIPTS["prelude.js"] = "0".repeat(64);
    try {
      expect(() => script("prelude.js")).toThrow("not the pinned script");
    } finally {
      SCRIPTS["prelude.js"] = pinned;
    }
    expect(() => script("other.js")).toThrow("not the pinned script");
  });
});
