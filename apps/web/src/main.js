import { AmorFatiEngine, SIGNAL_IDS, SIGNAL_META } from "@amorfati/core";
import { DEMO_POSTS, QUICK_SAMPLES } from "./demo-posts.js";
import { idbCacheHooks } from "./idb-cache.js";

const state = {
  mode: "highlight", // "highlight" | "collapse" | "vanish"
  redThreshold: 65,
  yellowThreshold: 35,
  vivid: false,
  filter: "all",
  posts: DEMO_POSTS.map((p) => ({ ...p, result: null, revealed: false })),
};

const els = {
  modelDot: document.getElementById("model-dot"),
  modelStatusText: document.getElementById("model-status-text"),
  progressWrap: document.getElementById("progress-wrap"),
  progressBar: document.getElementById("progress-bar"),
  modeBtns: Array.from(document.querySelectorAll("#mode-switcher .seg-btn")),
  threshSlider: document.getElementById("demo-thresh-slider"),
  threshVal: document.getElementById("demo-thresh-val"),
  vividCheck: document.getElementById("demo-vivid"),
  filterChips: Array.from(document.querySelectorAll("#filter-bar .filter-chip")),
  quickChips: document.getElementById("quick-chips"),
  composerInput: document.getElementById("composer-input"),
  composerSubmit: document.getElementById("composer-submit"),
  feed: document.getElementById("x-feed"),
  teleAvg: document.getElementById("tele-avg"),
  teleYes: document.getElementById("tele-yessayers"),
  teleYellow: document.getElementById("tele-yellow"),
  teleRed: document.getElementById("tele-red"),
  teleLat: document.getElementById("tele-latency"),
};

const baseHref = window.location.href.endsWith("/")
  ? window.location.href
  : window.location.pathname.endsWith(".html")
    ? window.location.href
    : `${window.location.origin}${window.location.pathname}/`;

const engine = new AmorFatiEngine({
  modelsBaseUrl: new URL("models/", baseHref).href,
  wasmPaths: new URL("ort/", baseHref).href,
  cacheHooks: idbCacheHooks,
  onProgress: (info) => {
    if (info.phase === "manifest") {
      els.modelStatusText.textContent = "Reading Amor Fati model manifest…";
      els.progressBar.style.width = "5%";
    } else if (info.phase === "cache_hit") {
      els.modelStatusText.textContent = "Loaded quantized model from local IndexedDB cache — compiling WASM…";
      els.progressBar.style.width = "92%";
    } else if (info.phase === "download") {
      const mbLoaded = (info.loaded / (1024 * 1024)).toFixed(1);
      const mbTotal = (info.total / (1024 * 1024)).toFixed(1);
      els.modelStatusText.textContent = `Downloading local INT8 ONNX model (${mbLoaded} / ${mbTotal} MB · cached permanently in browser)…`;
      els.progressBar.style.width = `${Math.max(8, info.percent)}%`;
    } else if (info.phase === "compile") {
      els.modelStatusText.textContent = "Warming up ONNX Runtime WebAssembly…";
      els.progressBar.style.width = "97%";
    } else if (info.phase === "ready") {
      els.modelDot.className = "status-dot ready";
      els.modelStatusText.textContent = "Local INT8 ONNX model active · 100% offline in-browser inference · 0 bytes sent to any server";
      els.progressBar.style.width = "100%";
      setTimeout(() => els.progressWrap.classList.add("done"), 600);
    }
  },
});

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function effectiveBand(doomPct) {
  if (doomPct >= state.redThreshold) return "red";
  if (doomPct >= state.yellowThreshold) return "yellow";
  return "green";
}

function gaugeSvg(doomPct, styleBand) {
  const r = 7;
  const circ = 2 * Math.PI * r;
  const dash = Math.max(0.06, Math.min(1, doomPct / 100)) * circ;
  return `
    <svg class="demo-gauge" viewBox="0 0 18 18" width="16" height="16" aria-hidden="true">
      <circle class="dg-track" cx="9" cy="9" r="${r}" />
      <circle class="dg-fill dg-${styleBand}" cx="9" cy="9" r="${r}" stroke-dasharray="${dash.toFixed(2)} ${circ.toFixed(2)}" />
    </svg>
  `;
}

function renderTelemetry() {
  const scored = state.posts.filter((p) => p.result);
  if (scored.length === 0) return;

  let doomSum = 0;
  let yesCount = 0;
  let yellowCount = 0;
  let redCount = 0;
  const lats = [];

  for (const p of scored) {
    const d = p.result.doomPct;
    const band = effectiveBand(d);
    doomSum += d;
    if (band === "red") redCount += 1;
    else if (band === "yellow") yellowCount += 1;
    if (band === "green" && d < 30 && (p.result.signals?.yes_sayer ?? 0) >= 0.42) {
      yesCount += 1;
    }
    if (p.result.latencyMs > 0) lats.push(p.result.latencyMs);
  }

  els.teleAvg.textContent = `${Math.round(doomSum / scored.length)}%`;
  els.teleYes.textContent = String(yesCount);
  els.teleYellow.textContent = String(yellowCount);
  els.teleRed.textContent = String(redCount);
  if (lats.length > 0) {
    lats.sort((a, b) => a - b);
    const p50 = lats[Math.floor(lats.length / 2)];
    els.teleLat.textContent = `${p50.toFixed(1)} ms`;
  }
}

function renderFeed() {
  document.documentElement.dataset.demoVivid = state.vivid ? "1" : "0";
  const visible = state.posts.filter((p) => {
    if (state.filter === "all") return true;
    if (state.filter === "yessayer") {
      if (p.result) {
        return effectiveBand(p.result.doomPct) === "green" && (p.result.signals?.yes_sayer ?? 0) >= 0.42;
      }
      return p.group === "yessayer";
    }
    return p.group === state.filter || p.lang === state.filter;
  });

  els.feed.innerHTML = "";

  for (const post of visible) {
    const res = post.result;
    const el = document.createElement("article");

    if (!res) {
      el.className = "tweet-card loading-card";
      el.innerHTML = `
        <div class="x-avatar">${escapeHtml(post.avatar)}</div>
        <div class="tweet-body">
          <div class="tweet-meta">
            <strong>${escapeHtml(post.name)}</strong>
            <span>${escapeHtml(post.handle)}</span>
            <span>· ${escapeHtml(post.time)}</span>
            <span class="lang-tag">${escapeHtml(post.langLabel)}</span>
          </div>
          <div class="scoring-pill">Scoring locally with ONNX…</div>
          <p class="tweet-text">${escapeHtml(post.text)}</p>
        </div>
      `;
      els.feed.appendChild(el);
      continue;
    }

    const doomPct = res.doomPct;
    const band = effectiveBand(doomPct);
    const isYesSayer = band === "green" && doomPct < 30 && (res.signals?.yes_sayer ?? 0) >= 0.42;
    const styleBand = isYesSayer ? "yessayer" : band;
    const shouldHide = !post.revealed && doomPct >= state.redThreshold && (state.mode === "collapse" || state.mode === "vanish");

    if (shouldHide && state.mode === "vanish") {
      continue;
    }

    if (shouldHide && state.mode === "collapse") {
      el.className = "tweet-card shielded-card";
      el.innerHTML = `
        <div class="shield-row">
          <div class="shield-copy">
            <span class="sun-mini">☀</span>
            <strong>Amor Fati</strong> shielded a <span class="shield-red">${doomPct}% doompost</span>
            <span class="shield-author">from ${escapeHtml(post.handle)} (${escapeHtml(post.langLabel)})</span>
          </div>
          <button type="button" class="peek-btn">Peek</button>
        </div>
      `;
      el.querySelector(".peek-btn").addEventListener("click", () => {
        post.revealed = true;
        renderFeed();
      });
      els.feed.appendChild(el);
      continue;
    }

    let tagText = "CLEAR";
    if (band === "red") tagText = doomPct >= 82 ? "▲ HEAVY DOOM" : "▲ DOOMPOST";
    else if (band === "yellow") tagText = "◐ MILD DOOM";
    else if (isYesSayer) tagText = "✦ YES-SAYER";

    const sigRows = SIGNAL_IDS.map((id) => {
      const m = SIGNAL_META[id];
      const pct = Math.round((res.signals?.[id] ?? 0) * 100);
      return `
        <div class="sig-row">
          <span>${m.label}</span>
          <div class="sig-track"><div class="sig-fill ${m.tone}" style="width:${pct}%"></div></div>
          <strong>${pct}%</strong>
        </div>
      `;
    }).join("");

    el.className = `tweet-card band-${band}${isYesSayer ? " band-yessayer" : ""}`;
    el.innerHTML = `
      <div class="x-avatar av-${styleBand}">${escapeHtml(post.avatar)}</div>
      <div class="tweet-body">
        <div class="tweet-meta">
          <strong>${escapeHtml(post.name)}</strong>
          <span>${escapeHtml(post.handle)}</span>
          <span>· ${escapeHtml(post.time)}</span>
          <span class="lang-tag">${escapeHtml(post.langLabel)}</span>
        </div>

        <div class="doom-ribbon">
          <button type="button" class="doom-pill pill-${styleBand}" title="Click to toggle 5-axis neural breakdown">
            ${gaugeSvg(doomPct, styleBand)}
            <span>${doomPct}% DOOM</span>
            <span class="pill-sep">·</span>
            <span>${tagText}</span>
          </button>
          <div class="doom-bar"><div class="doom-bar-fill fill-${styleBand}" style="width:${Math.max(4, doomPct)}%"></div></div>
          <span class="lat-badge">${res.latencyMs ? `${res.latencyMs} ms` : "local"}</span>
          ${post.revealed ? `<button type="button" class="reshield-btn">Re-shield</button>` : ""}
        </div>

        <div class="breakdown-panel hidden">
          <div class="breakdown-title">5-Axis Local Neural Breakdown</div>
          ${sigRows}
        </div>

        <p class="tweet-text">${escapeHtml(post.text)}</p>
      </div>
    `;

    const pill = el.querySelector(".doom-pill");
    const panel = el.querySelector(".breakdown-panel");
    pill.addEventListener("click", () => panel.classList.toggle("hidden"));

    const reshield = el.querySelector(".reshield-btn");
    if (reshield) {
      reshield.addEventListener("click", () => {
        post.revealed = false;
        renderFeed();
      });
    }

    els.feed.appendChild(el);
  }

  if (els.feed.children.length === 0) {
    els.feed.innerHTML = `<div class="empty-feed">☀ Every doompost in this view has been vanished. Only clear skies &amp; Yes-Sayers remain.</div>`;
  }
}

function populateBenchmarks(manifest) {
  const b = manifest?.benchmarks;
  if (!b) return;
  const setText = (id, txt) => {
    const el = document.getElementById(id);
    if (el) el.textContent = txt;
  };
  setText("m-size", `${b.sizeMB} MB`);
  setText("m-latency", `${b.cpuLatencyP50Ms} / ${b.cpuLatencyP95Ms} ms`);
  if (b.val) {
    setText("m-spearman", `${b.val.spearman.toFixed(3)} / ${(b.val.mae * 100).toFixed(1)}%`);
    setText("m-f1", `${b.val.doom_f1.toFixed(3)} / ${b.val.doom_auc.toFixed(3)}`);
  }
  if (b.stressSuite) {
    setText("m-fp", `${(b.stressSuite.hardNegativeFalsePositiveRate * 100).toFixed(1)}%`);
    setText(
      "m-stress",
      `${Math.round(b.stressSuite.doomRecallAt65 * 100)}% / ${(b.stressSuite.exactBandAcc * 100).toFixed(1)}%`
    );
  }
}

async function scoreCustomPost(text) {
  const clean = text.trim();
  if (!clean) return;
  els.composerSubmit.disabled = true;
  els.composerSubmit.textContent = "Scoring…";
  try {
    const res = await engine.scoreText(clean);
    const customPost = {
      id: `user-${Date.now()}`,
      name: "You (Live Test)",
      handle: "@you",
      avatar: "YO",
      lang: "custom",
      langLabel: "Your Post",
      group: "all",
      time: "now",
      text: clean,
      result: res,
      revealed: false,
    };
    state.posts.unshift(customPost);
    state.filter = "all";
    els.filterChips.forEach((c) => c.classList.toggle("active", c.dataset.filter === "all"));
    els.composerInput.value = "";
    renderTelemetry();
    renderFeed();
    // Auto-open breakdown on the newly scored post so visitors immediately see the 5 neural signals
    const firstPanel = els.feed.querySelector(".breakdown-panel");
    if (firstPanel) firstPanel.classList.remove("hidden");
  } finally {
    els.composerSubmit.disabled = false;
    els.composerSubmit.textContent = "Score & Post";
  }
}

async function init() {
  // Quick sample chips
  for (const s of QUICK_SAMPLES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "quick-chip";
    btn.textContent = s.label;
    btn.addEventListener("click", () => {
      els.composerInput.value = s.text;
      scoreCustomPost(s.text);
    });
    els.quickChips.appendChild(btn);
  }

  // Controls
  els.modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      els.modeBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderFeed();
    });
  });

  els.threshSlider.addEventListener("input", () => {
    state.redThreshold = Number(els.threshSlider.value);
    els.threshVal.textContent = `${state.redThreshold}%`;
    renderTelemetry();
    renderFeed();
  });

  els.vividCheck.addEventListener("change", () => {
    state.vivid = els.vividCheck.checked;
    renderFeed();
  });

  els.filterChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      state.filter = chip.dataset.filter;
      els.filterChips.forEach((c) => c.classList.toggle("active", c === chip));
      renderFeed();
    });
  });

  els.composerSubmit.addEventListener("click", () => scoreCustomPost(els.composerInput.value));
  els.composerInput.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      scoreCustomPost(els.composerInput.value);
    }
  });

  renderFeed();

  // Populate verified benchmarks immediately from manifest.json while ONNX weights stream
  fetch(new URL("models/manifest.json", baseHref).href)
    .then((r) => (r.ok ? r.json() : null))
    .then((m) => {
      if (m) populateBenchmarks(m);
    })
    .catch(() => {});

  try {
    await engine.init();
    populateBenchmarks(engine.manifest);

    // Score all showcase posts live on the user's device!
    for (const post of state.posts) {
      post.result = await engine.scoreText(post.text);
      renderTelemetry();
      renderFeed();
    }
  } catch (err) {
    els.modelDot.className = "status-dot error";
    els.modelStatusText.textContent = `Model load failed: ${err?.message || err}`;
  }
}

init();
