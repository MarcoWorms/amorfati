const OFFSCREEN_URL = "offscreen.html";

const DEFAULT_SETTINGS = {
  mode: "highlight", // "highlight" | "collapse" | "vanish"
  redThreshold: 65,
  yellowThreshold: 35,
  highlightCards: true,
  spotlightYesSayers: true,
  vividHighlights: false,
  showHud: true,
};

const sessionStats = {
  scanned: 0,
  green: 0,
  yellow: 0,
  red: 0,
  yesSayers: 0,
  doomSum: 0,
};

let creatingOffscreen = null;

async function ensureOffscreenDocument() {
  const existingUrl = chrome.runtime.getURL(OFFSCREEN_URL);
  if (chrome.runtime.getContexts) {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: ["OFFSCREEN_DOCUMENT"],
      documentUrls: [existingUrl],
    });
    if (contexts.length > 0) return;
  }
  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }
  creatingOffscreen = chrome.offscreen
    .createDocument({
      url: OFFSCREEN_URL,
      reasons: ["WORKERS"],
      justification: "Run local ONNX Runtime WebAssembly inference for Amor Fati doomposting detection.",
    })
    .catch((err) => {
      if (!String(err).includes("Only a single offscreen")) {
        throw err;
      }
    })
    .finally(() => {
      creatingOffscreen = null;
    });
  await creatingOffscreen;
}

async function sendToOffscreen(payload) {
  await ensureOffscreenDocument();
  let lastErr = null;
  for (let attempt = 0; attempt < 8; attempt++) {
    try {
      return await chrome.runtime.sendMessage({ ...payload, target: "offscreen" });
    } catch (err) {
      lastErr = err;
      const msg = String(err?.message || err);
      if (msg.includes("Receiving end does not exist") || msg.includes("message port closed")) {
        await new Promise((r) => setTimeout(r, 150 * (attempt + 1)));
        await ensureOffscreenDocument();
        continue;
      }
      throw err;
    }
  }
  throw lastErr || new Error("Offscreen ONNX host did not respond");
}

function updateBadge() {
  const count = sessionStats.red;
  chrome.action.setBadgeText({ text: count > 0 ? (count > 99 ? "99+" : String(count)) : "" });
  chrome.action.setBadgeBackgroundColor({ color: "#DC2626" });
}

chrome.runtime.onInstalled.addListener(async () => {
  const stored = await chrome.storage.sync.get(Object.keys(DEFAULT_SETTINGS));
  const merged = { ...DEFAULT_SETTINGS, ...stored };
  await chrome.storage.sync.set(merged);
  ensureOffscreenDocument().catch(() => {});
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || msg.target === "offscreen") return false;

  if (msg.type === "GET_SETTINGS") {
    chrome.storage.sync.get(DEFAULT_SETTINGS).then((settings) => {
      sendResponse({ ok: true, settings });
    });
    return true;
  }

  if (msg.type === "GET_STATS") {
    sendResponse({ ok: true, stats: { ...sessionStats } });
    return false;
  }

  if (msg.type === "RESET_STATS") {
    sessionStats.scanned = 0;
    sessionStats.green = 0;
    sessionStats.yellow = 0;
    sessionStats.red = 0;
    sessionStats.yesSayers = 0;
    sessionStats.doomSum = 0;
    updateBadge();
    sendResponse({ ok: true, stats: { ...sessionStats } });
    return false;
  }

  if (msg.type === "RECORD_STAT" && msg.result) {
    const r = msg.result;
    sessionStats.scanned += 1;
    sessionStats.doomSum += Number(r.doomPct || 0);
    if (r.band === "red") sessionStats.red += 1;
    else if (r.band === "yellow") sessionStats.yellow += 1;
    else sessionStats.green += 1;
    if (r.isYesSayer) sessionStats.yesSayers += 1;
    updateBadge();
    sendResponse({ ok: true, stats: { ...sessionStats } });
    return false;
  }

  if (msg.type === "GET_ENGINE_STATUS") {
    sendToOffscreen({ type: "GET_STATUS" })
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: String(err?.message || err) }));
    return true;
  }

  if (msg.type === "SCORE_TEXT") {
    sendToOffscreen({
      type: "SCORE_TEXT",
      text: msg.text,
      thresholds: msg.thresholds || null,
    })
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: String(err?.message || err) }));
    return true;
  }

  return false;
});
