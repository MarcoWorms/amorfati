import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const exportDir = path.join(rootDir, "training", "exported_models");
const webModelsDir = path.join(rootDir, "apps", "web", "public", "models");
const extModelsDir = path.join(rootDir, "apps", "extension", "public", "models");
const webOrtDir = path.join(rootDir, "apps", "web", "public", "ort");

const CHUNK_BYTES = 14 * 1024 * 1024; // 14 MB chunks (GitHub Pages friendly & fast parallel caching)

const manifestSrc = path.join(exportDir, "manifest.json");
if (!fs.existsSync(manifestSrc)) {
  console.error(`Missing ${manifestSrc}. Run Colab training/export or 'npm run models:download' first.`);
  process.exit(1);
}

const manifest = JSON.parse(fs.readFileSync(manifestSrc, "utf8"));
const modelFile = manifest.model.file;
const tokFile = manifest.model.tokenizerFile;
const modelBuf = fs.readFileSync(path.join(exportDir, modelFile));
const tokBuf = fs.readFileSync(path.join(exportDir, tokFile));

// Clean & prepare target model directories
for (const dir of [webModelsDir, extModelsDir]) {
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
}

// 1. Web (worms.io/amorfati): chunk into <=14MB parts for GitHub Pages compatibility
const parts = [];
let offset = 0;
let idx = 0;
while (offset < modelBuf.byteLength) {
  const slice = modelBuf.subarray(offset, Math.min(offset + CHUNK_BYTES, modelBuf.byteLength));
  const partName = `amorfati_int8.part${String(idx).padStart(2, "0")}.bin`;
  fs.writeFileSync(path.join(webModelsDir, partName), slice);
  parts.push(partName);
  offset += slice.byteLength;
  idx += 1;
}

const webManifest = structuredClone(manifest);
webManifest.model.parts = parts;
fs.writeFileSync(path.join(webModelsDir, tokFile), tokBuf);
fs.writeFileSync(path.join(webModelsDir, "manifest.json"), JSON.stringify(webManifest, null, 2) + "\n");

// 2. Chrome Extension: copy single local ONNX file directly (0 chunk overhead offline)
const extManifest = structuredClone(manifest);
delete extManifest.model.parts;
fs.writeFileSync(path.join(extModelsDir, modelFile), modelBuf);
fs.writeFileSync(path.join(extModelsDir, tokFile), tokBuf);
fs.writeFileSync(path.join(extModelsDir, "manifest.json"), JSON.stringify(extManifest, null, 2) + "\n");

// 3. Copy ONNX Runtime Web WASM assets into apps/web/public/ort/
const ortSrc = path.join(rootDir, "node_modules", "onnxruntime-web", "dist");
fs.rmSync(webOrtDir, { recursive: true, force: true });
fs.mkdirSync(webOrtDir, { recursive: true });
if (fs.existsSync(ortSrc)) {
  for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) {
    const srcFile = path.join(ortSrc, f);
    if (fs.existsSync(srcFile)) {
      fs.copyFileSync(srcFile, path.join(webOrtDir, f));
    }
  }
}

console.log(
  `Installed Amor Fati model (${(modelBuf.byteLength / (1024 * 1024)).toFixed(2)} MB) -> ` +
    `web (${parts.length} chunks) + extension (single offline ONNX) + ORT WASM.`
);
