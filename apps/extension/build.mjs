import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const extDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)));
const rootDir = path.resolve(extDir, "..", "..");
const distDir = path.join(extDir, "dist");
const publicDir = path.join(extDir, "public");
const zipPath = path.join(extDir, "amorfati-chrome-extension.zip");

fs.rmSync(distDir, { recursive: true, force: true });
fs.mkdirSync(distDir, { recursive: true });

// Copy static public files (manifest.json, popup.html, offscreen.html, icons/, models/, ort/)
fs.cpSync(publicDir, distDir, { recursive: true });

// Copy CSS assets
fs.mkdirSync(path.join(distDir, "content"), { recursive: true });
fs.mkdirSync(path.join(distDir, "popup"), { recursive: true });
fs.copyFileSync(
  path.join(extDir, "src", "content", "amorfati.css"),
  path.join(distDir, "content", "amorfati.css")
);
fs.copyFileSync(
  path.join(extDir, "src", "popup", "popup.css"),
  path.join(distDir, "popup", "popup.css")
);

// Copy ONNX Runtime Web WASM binaries from node_modules
const ortSrc = path.join(rootDir, "node_modules", "onnxruntime-web", "dist");
const ortDest = path.join(distDir, "ort");
fs.mkdirSync(ortDest, { recursive: true });
if (fs.existsSync(ortSrc)) {
  for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) {
    const srcFile = path.join(ortSrc, f);
    if (fs.existsSync(srcFile)) {
      fs.copyFileSync(srcFile, path.join(ortDest, f));
    }
  }
}

// Bundle scripts cleanly with esbuild
const entryPoints = [
  { in: "src/background/service-worker.js", out: "background/service-worker", format: "esm" },
  { in: "src/offscreen/offscreen.js", out: "offscreen/offscreen", format: "esm" },
  { in: "src/popup/popup.js", out: "popup/popup", format: "esm" },
  { in: "src/content/x-observer.js", out: "content/x-observer", format: "iife" },
];

for (const entry of entryPoints) {
  await build({
    entryPoints: [path.join(extDir, entry.in)],
    outfile: path.join(distDir, `${entry.out}.js`),
    bundle: true,
    format: entry.format,
    target: ["chrome120"],
    minify: true,
    define: {
      "process.env.NODE_ENV": '"production"',
    },
  });
}

// Package self-contained zip for GitHub Releases & worms.io/amorfati download CTA
fs.rmSync(zipPath, { force: true });
execFileSync("zip", ["-rq", zipPath, "."], { cwd: distDir, stdio: "inherit" });
const sizeMb = (fs.statSync(zipPath).size / (1024 * 1024)).toFixed(2);
console.log(`Built Chrome extension -> ${distDir} and ${zipPath} (${sizeMb} MB)`);
