import { AmorFatiEngine } from "@amorfati/core";

const engine = new AmorFatiEngine({
  modelsBaseUrl: chrome.runtime.getURL("models/"),
  wasmPaths: chrome.runtime.getURL("ort/"),
});

// Warm up immediately when offscreen host starts
engine.init().catch((err) => {
  console.error("[Amor Fati Offscreen] Warmup failed:", err);
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || msg.target !== "offscreen") return false;

  if (msg.type === "GET_STATUS") {
    engine
      .init()
      .then((status) => sendResponse({ ok: true, status }))
      .catch((err) => sendResponse({ ok: false, error: String(err?.message || err) }));
    return true;
  }

  if (msg.type === "SCORE_TEXT") {
    engine
      .scoreText(msg.text, msg.thresholds || null)
      .then((result) => sendResponse({ ok: true, result }))
      .catch((err) => sendResponse({ ok: false, error: String(err?.message || err) }));
    return true;
  }

  return false;
});
