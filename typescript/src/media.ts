// Token estimates for images in messages: OpenAI's tile rule on the size read from the image
// header of a base64 data URL or block; an image of unknown size counts as 1024×1024.

export const MEDIA_TYPES = new Set(["image_url", "image", "file", "input_image", "input_file"]);
const IMAGE_TYPES = new Set(["image_url", "image", "input_image"]);
const UNKNOWN: [number, number] = [1024, 1024];
const HEADER_B64_CHARS = 87_384;
const SIZES_KEPT = 512;
const sizes = new Map<string, [number, number]>();

type Part = Record<string, unknown>;

export function imageTokens(width: number, height: number, detail?: string | null): number {
  if (detail === "low") return 85;
  let scale = Math.min(1, 2048 / Math.max(width, height));
  width *= scale;
  height *= scale;
  scale = Math.min(1, 768 / Math.min(width, height));
  width *= scale;
  height *= scale;
  return 85 + 170 * Math.ceil(width / 512) * Math.ceil(height / 512);
}

function sizeFromBytes(data: Buffer): [number, number] | null {
  const ascii = (start: number, end: number) => data.subarray(start, end).toString("latin1");
  if (data.length >= 24 && data.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) {
    return [data.readUInt32BE(16), data.readUInt32BE(20)];
  }
  if (data.length >= 10 && (ascii(0, 6) === "GIF87a" || ascii(0, 6) === "GIF89a")) {
    return [data.readUInt16LE(6), data.readUInt16LE(8)];
  }
  if (data.length >= 30 && ascii(0, 4) === "RIFF" && ascii(8, 12) === "WEBP") {
    const chunk = ascii(12, 16);
    if (chunk === "VP8X") return [data.readUIntLE(24, 3) + 1, data.readUIntLE(27, 3) + 1];
    if (chunk === "VP8 ") return [data.readUInt16LE(26) & 0x3fff, data.readUInt16LE(28) & 0x3fff];
    if (chunk === "VP8L") {
      const bits = data.readUInt32LE(21);
      return [(bits & 0x3fff) + 1, ((bits >>> 14) & 0x3fff) + 1];
    }
  }
  if (data.length >= 2 && data[0] === 0xff && data[1] === 0xd8) {
    let i = 2;
    while (i + 9 < data.length) {
      if (data[i] !== 0xff) {
        i += 1;
        continue;
      }
      const marker = data[i + 1]!;
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        return [data.readUInt16BE(i + 7), data.readUInt16BE(i + 5)];
      }
      i += 2 + data.readUInt16BE(i + 2);
    }
  }
  return null;
}

function base64Of(part: Part): string | null {
  let url: unknown;
  if (part.type === "image_url") {
    url = part.image_url;
    if (url && typeof url === "object") url = (url as Part).url;
  } else if (part.type === "input_image") {
    url = part.image_url;
  } else {
    const source = (part.source as Part | undefined) ?? {};
    return ((source.type === "base64" ? source.data : part.data) as string | undefined) ?? null;
  }
  if (typeof url === "string" && url.startsWith("data:") && url.includes(",")) return url.slice(url.indexOf(",") + 1);
  return null;
}

/** Pixel size of an image content block; 1024×1024 when it cannot be read. */
export function imageSize(part: Part): [number, number] {
  const data = base64Of(part);
  if (!data) return UNKNOWN;
  const key = `${data.length}:${data.slice(0, 64)}:${data.slice(-64)}`;
  const hit = sizes.get(key);
  if (hit) {
    sizes.delete(key);
    sizes.set(key, hit);
    return hit;
  }
  const head = data.slice(0, HEADER_B64_CHARS);
  let size: [number, number] | null = null;
  try {
    size = sizeFromBytes(Buffer.from(head.slice(0, head.length - (head.length % 4)), "base64"));
  } catch {
    size = null;
  }
  const result: [number, number] = size && size[0] && size[1] ? size : UNKNOWN;
  sizes.set(key, result);
  if (sizes.size > SIZES_KEPT) sizes.delete(sizes.keys().next().value!);
  return result;
}

export function mediaParts(content: unknown): Part[] {
  if (!Array.isArray(content)) return [];
  return content.filter((p): p is Part => !!p && typeof p === "object" && MEDIA_TYPES.has(String((p as Part).type)));
}

/** Estimated tokens of the images in a message's content; other files count 0. */
export function mediaTokens(content: unknown): number {
  let total = 0;
  for (const part of mediaParts(content)) {
    if (!IMAGE_TYPES.has(String(part.type))) continue;
    const url = part.image_url;
    const detail = url && typeof url === "object" ? (url as Part).detail : part.detail;
    const [w, h] = imageSize(part);
    total += imageTokens(w, h, detail as string | undefined);
  }
  return total;
}
