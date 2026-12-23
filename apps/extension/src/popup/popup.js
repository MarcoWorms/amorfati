import { SIGNAL_IDS, SIGNAL_META } from "@amorfati/core/taxonomy";

const DEFAULT_SETTINGS = {
  mode: "highlight",
  redThreshold: 65,
  yellowThreshold: 35,
  highlightCards: true,
  spotlightYesSayers: true,
  vividHighlights: false,
  showHud: true,
};

const els = {
  enginePill: document.getElementById("engine-pill"),
  engineLabel: document.getElementById("engine-label"),
  modeBtns: Array.from(document.querySelectorAll(".mode-btn")),
  slider: document.getElementById("threshold-slider"),
  thresholdVal: document.getElementById("threshold-val"),
  yellowMax: document.getElementById("yellow-max"),
  redMin: document.getElementById("red-min"),
  optHighlight: document.getElementById("opt-highlight"),
  optYesSayers: document.getElementById("opt-yessayers"),
  optVivid: document.getElementById("opt-vivid"),
  optHud: document.getElementById("opt-hud"),
  statScanned: document.getElementById("stat-scanned"),
  statAvg: document.getElementById("stat-avg"),
  statYesSayers: document.getElementById("stat-yessayers"),
  statRed: document.getElementById("stat-red"),
  barGreen: document.getElementById("bar-green"),
  barYellow: document.getElementById("bar-yellow"),
  barRed: document.getElementById("bar-red"),
  resetStats: document.getElementById("reset-stats"),
  testInput: document.getElementById("test-input"),
  testBtn: document.getElementById("test-btn"),
  testLatency: document.getElementById("test-latency"),
  testResult: document.getElementById("test-result"),
};

let currentSettings = { ...DEFAULT_SETTINGS };

function renderSettings() {
  els.modeBtns.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === currentSettings.mode);
  });
  els.slider.value = String(currentSettings.redThreshold);
  els.thresholdVal.textContent = `${currentSettings.redThreshold}%`;
  els.yellowMax.textContent = String(Math.max(35, currentSettings.redThreshold - 1));
  els.redMin.textContent = String(currentSettings.redThreshold);
  els.optHighlight.checked = Boolean(currentSettings.highlightCards);
  els.optYesSayers.checked = Boolean(currentSettings.spotlightYesSayers);
  els.optVivid.checked = Boolean(currentSettings.vividHighlights);
  els.optHud.checked = Boolean(currentSettings.showHud);
}

function renderStats(stats) {
  const scanned = stats.scanned || 0;
  const avg = scanned > 0 ? Math.round((stats.doomSum || 0) / scanned) : 0;
  els.statScanned.textContent = String(scanned);
  els.statAvg.textContent = `${avg}%`;
  els.statYesSayers.textContent = String(stats.yesSayers || 0);
  els.statRed.textContent = String(stats.red || 0);

  if (scanned > 0) {
    const g = ((stats.green || 0) / scanned) * 100;
    const y = ((stats.yellow || 0) / scanned) * 100;
    const r = ((stats.red || 0) / scanned) * 100;
    els.barGreen.style.width = `${g.toFixed(1)}%`;
    els.barYellow.style.width = `${y.toFixed(1)}%`;
    els.barRed.style.width = `${r.toFixed(1)}%`;
  } else {
    els.barGreen.style.width = "34%";
    els.barYellow.style.width = "33%";
    els.barRed.style.width = "33%";
  }
}

async function savePatch(patch) {
  currentSettings = { ...currentSettings, ...patch };
  renderSettings();
  await chrome.storage.sync.set(patch);
}

async function refreshEngineStatus() {
  try {
    const res = await chrome.runtime.sendMessage({ type: "GET_ENGINE_STATUS" });
    if (res?.ok && res.status?.ready) {
      els.enginePill.className = "engine-pill ready";
      els.engineLabel.textContent = "Local ONNX Ready";
    } else {
      els.enginePill.className = "engine-pill error";
      els.engineLabel.textContent = "Model Error";
    }
  } catch {
    els.enginePill.className = "engine-pill error";
    els.engineLabel.textContent = "Offline";
  }
}

async function runLiveTest() {
  const text = els.testInput.value.trim();
  if (!text) return;
  els.testBtn.disabled = true;
  els.testBtn.textContent = "Scoring…";

  try {
    const res = await chrome.runtime.sendMessage({
      type: "SCORE_TEXT",
      text,
      thresholds: {
        redThreshold: currentSettings.redThreshold / 100,
        yellowThreshold: currentSettings.yellowThreshold / 100,
      },
    });
    if (!res?.ok || !res.result) {
      els.testResult.className = "test-result";
      els.testResult.textContent = res?.error || "Could not score post.";
      return;
    }

    const r = res.result;
    els.testLatency.textContent = `${r.latencyMs || 0} ms local · 0 bytes sent`;
    const colorClass = r.isYesSayer ? "yessayer" : r.band;
    const rows = SIGNAL_IDS.map((id) => {
      const pct = Math.round((r.signals?.[id] ?? 0) * 100);
      const m = SIGNAL_META[id];
      return `
        <div class="res-row">
          <span>${m.shortLabel}</span>
          <div class="res-track"><div class="res-fill ${m.tone}" style="width:${pct}%"></div></div>
          <strong>${pct}%</strong>
        </div>
      `;
    }).join("");

    els.testResult.className = `test-result res-${colorClass}`;
    els.testResult.innerHTML = `
      <div class="res-top">
        <span class="res-score">${r.doomPct}% DOOM</span>
        <span class="res-badge">${r.isYesSayer ? "✦ YES-SAYER" : r.verdictLabel.toUpperCase()}</span>
      </div>
      <div class="res-signals">${rows}</div>
    `;
  } finally {
    els.testBtn.disabled = false;
    els.testBtn.textContent = "Score Locally";
  }
}

async function init() {
  const [settingsRes, statsRes] = await Promise.all([
    chrome.runtime.sendMessage({ type: "GET_SETTINGS" }),
    chrome.runtime.sendMessage({ type: "GET_STATS" }),
  ]);

  if (settingsRes?.ok && settingsRes.settings) {
    currentSettings = { ...DEFAULT_SETTINGS, ...settingsRes.settings };
  }
  renderSettings();

  if (statsRes?.ok && statsRes.stats) {
    renderStats(statsRes.stats);
  }

  refreshEngineStatus();

  els.modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => savePatch({ mode: btn.dataset.mode }));
  });

  els.slider.addEventListener("input", () => {
    const val = Number(els.slider.value);
    currentSettings.redThreshold = val;
    renderSettings();
  });
  els.slider.addEventListener("change", () => {
    savePatch({ redThreshold: Number(els.slider.value) });
  });

  els.optHighlight.addEventListener("change", () => savePatch({ highlightCards: els.optHighlight.checked }));
  els.optYesSayers.addEventListener("change", () => savePatch({ spotlightYesSayers: els.optYesSayers.checked }));
  els.optVivid.addEventListener("change", () => savePatch({ vividHighlights: els.optVivid.checked }));
  els.optHud.addEventListener("change", () => savePatch({ showHud: els.optHud.checked }));

  els.resetStats.addEventListener("click", async () => {
    const res = await chrome.runtime.sendMessage({ type: "RESET_STATS" });
    if (res?.ok && res.stats) renderStats(res.stats);
  });

  els.testBtn.addEventListener("click", runLiveTest);
  els.testInput.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      runLiveTest();
    }
  });
}

init();
