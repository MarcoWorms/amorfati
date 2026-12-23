import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const exportDir = path.join(rootDir, "training", "exported_models");
const releaseBase =
  process.env.AMORFATI_RELEASE_URL ||
  "https://github.com/MarcoWorms/amorfati/releases/latest/download";

const files = ["amorfati_int8.onnx", "tokenizer.json", "manifest.json"];

fs.mkdirSync(exportDir, { recursive: true });

for (const file of files) {
  const url = `${releaseBase}/${file}`;
  const dest = path.join(exportDir, file);
  console.log(`Downloading ${url} ...`);
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to download ${url} (HTTP ${res.status})`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(dest, buf);
  console.log(`  Saved ${file} (${(buf.byteLength / (1024 * 1024)).toFixed(2)} MB)`);
}

execFileSync("node", [path.join(rootDir, "scripts", "install-models.mjs")], { stdio: "inherit" });
