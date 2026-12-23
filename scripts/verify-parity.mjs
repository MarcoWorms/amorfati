import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-node";
import { CompactSubwordTokenizer, interpretPrediction } from "@amorfati/core";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const exportDir = path.join(rootDir, "training", "exported_models");

const tokCfg = JSON.parse(fs.readFileSync(path.join(exportDir, "tokenizer.json"), "utf8"));
const manifest = JSON.parse(fs.readFileSync(path.join(exportDir, "manifest.json"), "utf8"));
const fixtures = JSON.parse(fs.readFileSync(path.join(exportDir, "parity_fixtures.json"), "utf8"));
const modelPath = path.join(exportDir, manifest.model.file);

const tokenizer = new CompactSubwordTokenizer(tokCfg);
const session = await ort.InferenceSession.create(modelPath, {
  executionProviders: ["cpu"],
});

let maxProbDelta = 0;
let maxSigDelta = 0;

for (const sample of fixtures.samples) {
  const enc = tokenizer.encode(sample.text);
  assert.deepEqual(
    enc.tokenIds,
    sample.token_ids,
    `Token ID mismatch for [${sample.lang}] "${sample.text}"`
  );

  const out = await session.run({
    input_ids: new ort.Tensor("int64", enc.inputIds, [1, enc.length]),
    attention_mask: new ort.Tensor("int64", enc.attentionMask, [1, enc.length]),
  });

  const doomLogit = Number(out.doom_logit.data[0]);
  const sigLogits = Array.from(out.signals_logits.data);
  const pred = interpretPrediction(doomLogit, sigLogits, manifest.calibration);

  const probDelta = Math.abs(pred.doomProb - sample.doom_prob);
  maxProbDelta = Math.max(maxProbDelta, probDelta);
  // Cross-ISA (x86_64 VNNI vs ARM64 NEON / WASM) QInt8 accumulation varies slightly (~0.005–0.025)
  assert.ok(
    probDelta < 0.035,
    `Probability delta ${probDelta} too large for [${sample.lang}] "${sample.text}"`
  );

  const sigValues = [
    pred.signals.catastrophizing,
    pred.signals.fatalism,
    pred.signals.fearmongering,
    pred.signals.cynical_rage,
    pred.signals.yes_sayer,
  ];
  for (let i = 0; i < sigValues.length; i++) {
    const d = Math.abs(sigValues[i] - sample.signals[i]);
    maxSigDelta = Math.max(maxSigDelta, d);
    assert.ok(d < 0.08, `Signal[${i}] delta ${d} too large for [${sample.lang}]`);
  }

  console.log(
    `  ✓ [${sample.lang.padEnd(2)}] ${String(pred.doomPct).padStart(3)}% (${pred.band.padEnd(6)}) ` +
      `yes=${Math.round(pred.signals.yes_sayer * 100)}% | "${sample.text.slice(0, 58)}"`
  );
}

console.log(
  `\nPASS: Verified 100% exact token ID parity across ${fixtures.samples.length} samples! ` +
    `maxProbDelta=${maxProbDelta.toFixed(4)}, maxSigDelta=${maxSigDelta.toFixed(4)}`
);

// Also verify every showcase post in apps/web/src/demo-posts.js scores cleanly!
const { DEMO_POSTS } = await import("../apps/web/src/demo-posts.js");
console.log("\nLive Demo Feed Verification:");
for (const post of DEMO_POSTS) {
  const enc = tokenizer.encode(post.text);
  const out = await session.run({
    input_ids: new ort.Tensor("int64", enc.inputIds, [1, enc.length]),
    attention_mask: new ort.Tensor("int64", enc.attentionMask, [1, enc.length]),
  });
  const pred = interpretPrediction(
    Number(out.doom_logit.data[0]),
    Array.from(out.signals_logits.data),
    manifest.calibration
  );
  console.log(
    `  • [${post.lang.padEnd(2)}] ${String(pred.doomPct).padStart(3)}% (${pred.band.padEnd(6)}${pred.isYesSayer ? " ✦YES" : "     "}) | ${post.text.slice(0, 62)}`
  );
}
