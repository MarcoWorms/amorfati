import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outDirs = [
  path.join(rootDir, "apps", "extension", "public", "icons"),
  path.join(rootDir, "apps", "web", "public", "icons"),
];

// Minimal CRC32 + PNG encoder (zero external image dependencies)
const crcTable = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) {
    c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  crcTable[n] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, "ascii");
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crc]);
}

function encodePng(width, height, rgba) {
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (width * 4 + 1)] = 0; // filter: None
    rgba.copy(raw, y * (width * 4 + 1) + 1, y * width * 4, (y + 1) * width * 4);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", idat),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

function renderIcon(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const cx = (size - 1) / 2;
  const cy = (size - 1) / 2;
  const r = size * 0.48;
  const corner = size * 0.24;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      // Rounded square mask
      const dx = Math.abs(x - cx) - (r - corner);
      const dy = Math.abs(y - cy) - (r - corner);
      const distRect = Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) - corner;
      const alphaMask = Math.max(0, Math.min(1, 0.5 - distRect));
      if (alphaMask <= 0) continue;

      // Deep obsidian base with warm solar glow gradient
      const nx = (x - cx) / r;
      const ny = (y - cy) / r;
      const distCenter = Math.hypot(nx, ny);
      const angle = Math.atan2(ny, nx);

      // Background dark obsidian -> warm gold rim
      let cr = 13 + Math.max(0, 1 - distCenter) * 26;
      let cg = 15 + Math.max(0, 1 - distCenter) * 22;
      let cb = 22 + Math.max(0, 1 - distCenter) * 8;

      // Subtle emerald-gold outer ring
      if (distCenter > 0.80 && distCenter < 0.96) {
        const ringMix = 1 - Math.abs(distCenter - 0.88) / 0.08;
        cr = cr * (1 - ringMix * 0.65) + 234 * (ringMix * 0.65);
        cg = cg * (1 - ringMix * 0.65) + 179 * (ringMix * 0.65);
        cb = cb * (1 - ringMix * 0.65) + 8 * (ringMix * 0.65);
      }

      // 8 radiant Stoic sun rays
      const rayWave = Math.cos(angle * 8);
      const rayRadius = 0.42 + Math.max(0, rayWave) * 0.30;
      const inRay = distCenter < rayRadius && distCenter > 0.30;
      const inCore = distCenter <= 0.34;

      if (inCore || inRay) {
        const edge = inCore
          ? Math.max(0, Math.min(1, (0.36 - distCenter) * size * 0.35))
          : Math.max(0, Math.min(1, (rayRadius - distCenter) * size * 0.32));
        // Solar gold gradient (#fde047 center -> #f59e0b edge)
        const sunR = 252 - distCenter * 20;
        const sunG = 224 - distCenter * 75;
        const sunB = 71 - distCenter * 60;
        cr = cr * (1 - edge) + sunR * edge;
        cg = cg * (1 - edge) + sunG * edge;
        cb = cb * (1 - edge) + sunB * edge;
      }

      // Small emerald Yes-Sayer jewel in the very center of the sun
      if (distCenter < 0.12) {
        const gemMix = Math.max(0, Math.min(1, (0.12 - distCenter) * size * 0.6));
        cr = cr * (1 - gemMix) + 34 * gemMix;
        cg = cg * (1 - gemMix) + 197 * gemMix;
        cb = cb * (1 - gemMix) + 94 * gemMix;
      }

      const idx = (y * size + x) * 4;
      rgba[idx] = Math.round(Math.max(0, Math.min(255, cr)));
      rgba[idx + 1] = Math.round(Math.max(0, Math.min(255, cg)));
      rgba[idx + 2] = Math.round(Math.max(0, Math.min(255, cb)));
      rgba[idx + 3] = Math.round(alphaMask * 255);
    }
  }
  return encodePng(size, size, rgba);
}

for (const dir of outDirs) {
  fs.mkdirSync(dir, { recursive: true });
}

for (const size of [16, 32, 48, 128]) {
  const png = renderIcon(size);
  for (const dir of outDirs) {
    fs.writeFileSync(path.join(dir, `icon-${size}.png`), png);
  }
}

console.log("Generated Amor Fati PNG icons (16, 32, 48, 128) for extension & web.");
