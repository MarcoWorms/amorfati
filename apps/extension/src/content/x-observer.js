import { SIGNAL_IDS, SIGNAL_META } from "@amorfati/core/taxonomy";

const DEFAULT_SETTINGS = {
  mode: "highlight", // "highlight" | "collapse" | "vanish"
  redThreshold: 65,
  yellowThreshold: 35,
  highlightCards: true,
  spotlightYesSayers: true,
  vividHighlights: false,
  showHud: true,
};

let settings = { ...DEFAULT_SETTINGS };
const tweetRecords = new WeakMap(); // article -> { text, result, revealed, pending }
const activeArticles = new Set();
const localStats = { scanned: 0, doomSum: 0, red: 0, yellow: 0, green: 0, yesSayers: 0 };

let hudEl = null;
let lastErrorMsg = null;

function detectTheme() {
  const bg = getComputedStyle(document.body).backgroundColor || "";
  const m = bg.match(/\d+/g);
  if (!m || m.length < 3) return "dark";
  const [r, g, b] = m.map(Number);
  const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  if (lum > 0.65) return "light";
  if (b > r + 10) return "dim";
  return "dark";
}

function syncBodyTheme() {
  document.documentElement.dataset.afTheme = detectTheme();
  document.documentElement.dataset.afVivid = settings.vividHighlights ? "1" : "0";
}

function isPostArticle(article) {
  // Never process nested quoted-post <article> separately (scored with its parent post)
  if (article.parentElement && article.parentElement.closest("article")) {
    return false;
  }
  if (article.getAttribute("data-testid") === "tweet") return true;
  if (article.querySelector('[data-testid="tweetText"]')) return true;
  if (article.querySelector('[id$="-text"]')) return true;
  if (article.querySelector('[id$="-author"], [data-engagement-action], a[href*="/status/"]')) return true;
  if (article.querySelector('div[dir="auto"][lang]')) return true;
  return false;
}

function findTextNodes(article) {
  // 1. Legacy X React Native Web DOM (covers both outer post and nested quote posts)
  const legacy = article.querySelectorAll('[data-testid="tweetText"]');
  if (legacy.length > 0) return Array.from(legacy);

  // 2. Modern 2026 X Tailwind + Base UI DOM:
  //    Outer post uses span[id$="-text"]; nested quoted <article> uses div[dir="auto"][lang]
  const nodes = Array.from(article.querySelectorAll('[id$="-text"]'));
  const nestedLangDivs = Array.from(article.querySelectorAll('article div[dir="auto"][lang]')).filter(
    (el) => !el.closest('[id$="-author"], [id$="-social"], [id$="-counts"], .af-ribbon-wrap, .af-shield-bar')
  );
  if (nodes.length > 0 || nestedLangDivs.length > 0) {
    return [...nodes, ...nestedLangDivs];
  }

  // 3. Fallback: auto-direction language-tagged post body containers
  return Array.from(article.querySelectorAll('div[dir="auto"][lang]')).filter((el) => {
    if (el.closest('[id$="-author"], [id$="-social"], [id$="-counts"], .af-ribbon-wrap, .af-shield-bar')) {
      return false;
    }
    return true;
  });
}

function extractNodeText(node) {
  let chunk = "";
  const walk = (el) => {
    for (const child of el.childNodes) {
      if (child.nodeType === Node.TEXT_NODE) {
        chunk += child.textContent || "";
      } else if (child.nodeType === Node.ELEMENT_NODE) {
        if (child.classList?.contains("af-ribbon-wrap") || child.classList?.contains("af-shield-bar")) {
          continue;
        }
        if (child.tagName === "IMG" && child.getAttribute("alt")) {
          chunk += child.getAttribute("alt");
        } else if (child.tagName === "BR") {
          chunk += " ";
        } else {
          walk(child);
        }
      }
    }
  };
  walk(node);
  return chunk.replace(/\s+/g, " ").trim();
}

function extractTweetText(article) {
  const nodes = findTextNodes(article);
  if (nodes.length === 0) return "";
  const seen = new Set();
  const parts = [];
  for (const node of nodes) {
    const trimmed = extractNodeText(node);
    if (trimmed && !seen.has(trimmed)) {
      seen.add(trimmed);
      parts.push(trimmed);
    }
  }
  return parts.join(" — ").trim();
}

function findRibbonAnchor(article) {
  const isOuter = (el) => el.closest("article") === article;

  // Legacy X
  const legacy = Array.from(article.querySelectorAll('[data-testid="tweetText"]')).find(isOuter);
  if (legacy && legacy.parentElement) {
    return { parent: legacy.parentElement, before: legacy };
  }

  // Modern 2026 X: insert block ribbon right above the div[dir="auto"] wrapping span[id$="-text"]
  const modernText = Array.from(article.querySelectorAll('[id$="-text"]')).find(isOuter);
  if (modernText) {
    const block = modernText.closest('div[dir="auto"]') || modernText.parentElement;
    if (block && block.parentElement) {
      return { parent: block.parentElement, before: block };
    }
  }

  // Fallback: first outer div[dir="auto"][lang]
  const langDiv = Array.from(article.querySelectorAll('div[dir="auto"][lang]')).find(
    (el) => isOuter(el) && !el.closest('[id$="-author"], [id$="-social"], [id$="-counts"]')
  );
  if (langDiv && langDiv.parentElement) {
    return { parent: langDiv.parentElement, before: langDiv };
  }

  // Quote-only or media-only post: insert right after the outer author header
  const author = Array.from(article.querySelectorAll('[id$="-author"]')).find(isOuter);
  if (author && author.parentElement) {
    return { parent: author.parentElement, before: author.nextSibling };
  }

  return { parent: article, before: article.firstChild };
}

function getEffectiveBand(doomPct) {
  if (doomPct >= settings.redThreshold) return "red";
  if (doomPct >= settings.yellowThreshold) return "yellow";
  return "green";
}

function createGaugeSvg(doomPct, band) {
  const radius = 7;
  const circ = 2 * Math.PI * radius;
  const dash = Math.max(0.06, Math.min(1, doomPct / 100)) * circ;
  return `
    <svg class="af-gauge" viewBox="0 0 18 18" width="16" height="16" aria-hidden="true">
      <circle class="af-gauge-track" cx="9" cy="9" r="${radius}" />
      <circle class="af-gauge-fill af-stroke-${band}" cx="9" cy="9" r="${radius}"
        stroke-dasharray="${dash.toFixed(2)} ${circ.toFixed(2)}" />
    </svg>
  `;
}

function buildBreakdownHtml(result) {
  const rows = SIGNAL_IDS.map((id) => {
    const meta = SIGNAL_META[id];
    const pct = Math.round((result.signals?.[id] ?? 0) * 100);
    const barClass = meta.tone === "affirm" ? "af-bar-affirm" : "af-bar-doom";
    return `
      <div class="af-sig-row">
        <span class="af-sig-label">${meta.label}</span>
        <div class="af-sig-track"><div class="af-sig-fill ${barClass}" style="width:${pct}%"></div></div>
        <span class="af-sig-pct">${pct}%</span>
      </div>
    `;
  }).join("");

  return `
    <div class="af-popover-head">
      <span class="af-popover-title">Amor Fati Neural Breakdown</span>
      <span class="af-popover-meta">${result.latencyMs ? `${result.latencyMs} ms` : "cached"} · local ONNX</span>
    </div>
    <div class="af-sig-list">${rows}</div>
  `;
}

function applyPresentation(article, rec) {
  const { result, revealed } = rec;
  if (!result) return;

  const doomPct = result.doomPct;
  const band = getEffectiveBand(doomPct);
  const isYesSayer =
    settings.spotlightYesSayers &&
    band === "green" &&
    doomPct < 30 &&
    (result.signals?.yes_sayer ?? 0) >= 0.42;

  const shouldHide =
    !revealed &&
    doomPct >= settings.redThreshold &&
    (settings.mode === "collapse" || settings.mode === "vanish");

  // Clean previous classes
  article.classList.remove(
    "af-card",
    "af-card-green",
    "af-card-yellow",
    "af-card-red",
    "af-card-yessayer",
    "af-vanished",
    "af-collapsed"
  );

  // Clean old shield bar if any
  const oldShield = article.querySelector(":scope > .af-shield-bar");
  if (oldShield) oldShield.remove();

  // Remove old ribbon belonging to this outer article
  for (const oldRibbon of article.querySelectorAll(".af-ribbon-wrap")) {
    if (oldRibbon.closest("article") === article) {
      oldRibbon.remove();
    }
  }

  // Restore hidden inner children before deciding
  for (const child of article.children) {
    if (child.dataset?.afHiddenChild === "1") {
      child.style.display = "";
      delete child.dataset.afHiddenChild;
    }
  }

  if (shouldHide && settings.mode === "vanish") {
    article.classList.add("af-vanished");
    return;
  }

  if (shouldHide && settings.mode === "collapse") {
    article.classList.add("af-collapsed");
    for (const child of article.children) {
      child.dataset.afHiddenChild = "1";
      child.style.display = "none";
    }
    const shield = document.createElement("div");
    shield.className = "af-shield-bar";
    shield.innerHTML = `
      <div class="af-shield-left">
        <span class="af-shield-sun" aria-hidden="true">☀</span>
        <span class="af-shield-copy">
          <strong>Amor Fati</strong> shielded a <span class="af-shield-pct">${doomPct}% doompost</span>
          <span class="af-shield-driver">· ${result.topDriver?.shortLabel || "Doom"}</span>
        </span>
      </div>
      <button type="button" class="af-shield-peek">Peek</button>
    `;
    shield.querySelector(".af-shield-peek").addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      rec.revealed = true;
      applyPresentation(article, rec);
    });
    article.prepend(shield);
    return;
  }

  // Visible card: apply Green / Yellow / Red highlight if enabled
  if (settings.highlightCards) {
    article.classList.add("af-card", `af-card-${band}`);
    if (isYesSayer) {
      article.classList.add("af-card-yessayer");
    }
  }

  const anchor = findRibbonAnchor(article);
  if (!anchor || !anchor.parent) return;

  const wrap = document.createElement("div");
  wrap.className = "af-ribbon-wrap";

  let badgeLabel = "CLEAR";
  let badgeIcon = "";
  if (band === "red") {
    badgeLabel = doomPct >= 82 ? "HEAVY DOOM" : "DOOMPOST";
    badgeIcon = "▲";
  } else if (band === "yellow") {
    badgeLabel = "MILD DOOM";
    badgeIcon = "◐";
  } else if (isYesSayer) {
    badgeLabel = "YES-SAYER";
    badgeIcon = "✦";
  }

  const pillClass = isYesSayer ? "af-pill af-pill-yessayer" : `af-pill af-pill-${band}`;

  wrap.innerHTML = `
    <div class="af-ribbon-row">
      <button type="button" class="${pillClass}" title="Click for Amor Fati neural breakdown">
        ${createGaugeSvg(doomPct, isYesSayer ? "yessayer" : band)}
        <span class="af-pill-score">${doomPct}% DOOM</span>
        <span class="af-pill-sep">·</span>
        <span class="af-pill-tag">${badgeIcon ? `${badgeIcon} ` : ""}${badgeLabel}</span>
      </button>
      <div class="af-meter-bar" aria-hidden="true">
        <div class="af-meter-fill af-fill-${isYesSayer ? "yessayer" : band}" style="width:${Math.max(4, doomPct)}%"></div>
      </div>
      ${
        revealed
          ? `<button type="button" class="af-mini-action" data-af-reshield="1">Re-shield</button>`
          : ""
      }
    </div>
    <div class="af-popover af-hidden">${buildBreakdownHtml(result)}</div>
  `;

  const pillBtn = wrap.querySelector(".af-pill");
  const popover = wrap.querySelector(".af-popover");
  pillBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    popover.classList.toggle("af-hidden");
  });

  const reshieldBtn = wrap.querySelector("[data-af-reshield]");
  if (reshieldBtn) {
    reshieldBtn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      rec.revealed = false;
      applyPresentation(article, rec);
    });
  }

  anchor.parent.insertBefore(wrap, anchor.before || null);
}

function updateHud() {
  if (!settings.showHud) {
    if (hudEl) {
      hudEl.remove();
      hudEl = null;
    }
    return;
  }

  if (!hudEl) {
    hudEl = document.createElement("div");
    hudEl.className = "af-hud";
    hudEl.innerHTML = `
      <div class="af-hud-top">
        <span class="af-hud-brand"><span class="af-hud-sun">☀</span> AMOR FATI</span>
        <span class="af-hud-avg" id="af-hud-avg">Warming up…</span>
      </div>
      <div class="af-hud-modes">
        <button type="button" data-af-mode="highlight">Doom %</button>
        <button type="button" data-af-mode="collapse">Shield</button>
        <button type="button" data-af-mode="vanish">Hide</button>
      </div>
    `;
    hudEl.querySelectorAll("[data-af-mode]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const nextMode = btn.dataset.afMode;
        settings.mode = nextMode;
        chrome.storage.sync.set({ mode: nextMode });
        rerenderAll();
        updateHud();
      });
    });
    document.body.appendChild(hudEl);
  }

  const avg = localStats.scanned > 0 ? Math.round(localStats.doomSum / localStats.scanned) : 0;
  const avgEl = hudEl.querySelector("#af-hud-avg");
  if (avgEl) {
    if (localStats.scanned > 0) {
      avgEl.textContent = `${avg}% avg · ${localStats.yesSayers} ✦ · ${localStats.red} ▲`;
    } else if (lastErrorMsg) {
      avgEl.textContent = "Warming ONNX…";
    } else {
      avgEl.textContent = "Scanning timeline…";
    }
  }

  hudEl.querySelectorAll("[data-af-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.afMode === settings.mode);
  });
}

function rerenderAll() {
  syncBodyTheme();
  for (const article of activeArticles) {
    if (!article.isConnected) {
      activeArticles.delete(article);
      continue;
    }
    const rec = tweetRecords.get(article);
    if (rec?.result) {
      applyPresentation(article, rec);
    }
  }
}

async function processArticle(article) {
  if (!isPostArticle(article)) return;

  const text = extractTweetText(article);
  if (!text || text.length < 4) return;

  const existing = tweetRecords.get(article);
  if (existing && existing.text === text && (existing.result || existing.pending)) {
    return;
  }

  const rec = { text, result: null, revealed: false, pending: true };
  tweetRecords.set(article, rec);
  activeArticles.add(article);

  try {
    // Do not pass thresholds so offscreen AmorFatiEngine's LRU scoreCache hits at 0 ms!
    const response = await chrome.runtime.sendMessage({
      type: "SCORE_TEXT",
      text,
    });
    rec.pending = false;

    if (!response?.ok || !response.result) {
      lastErrorMsg = response?.error || "Engine warming up";
      // Remove failed record so the next mutation/scroll retries cleanly
      if (tweetRecords.get(article) === rec) {
        tweetRecords.delete(article);
      }
      updateHud();
      setTimeout(() => scheduleScan(), 1200);
      return;
    }

    // Check article wasn't recycled by X virtual scroll with different text
    if (tweetRecords.get(article) !== rec) return;

    lastErrorMsg = null;
    rec.result = response.result;
    const band = getEffectiveBand(rec.result.doomPct);
    localStats.scanned += 1;
    localStats.doomSum += rec.result.doomPct;
    if (band === "red") localStats.red += 1;
    else if (band === "yellow") localStats.yellow += 1;
    else localStats.green += 1;
    if (rec.result.isYesSayer) localStats.yesSayers += 1;

    chrome.runtime.sendMessage({
      type: "RECORD_STAT",
      result: { ...rec.result, band },
    }).catch(() => {});

    applyPresentation(article, rec);
    updateHud();
  } catch (err) {
    rec.pending = false;
    lastErrorMsg = String(err?.message || err);
    if (tweetRecords.get(article) === rec) {
      tweetRecords.delete(article);
    }
    updateHud();
    if (!lastErrorMsg.includes("Extension context invalidated")) {
      setTimeout(() => scheduleScan(), 1500);
    }
  }
}

function scanVisibleTweets() {
  const articles = document.querySelectorAll("article");
  for (const article of articles) {
    processArticle(article);
  }
}

let scanTimer = null;
function scheduleScan() {
  if (scanTimer) return;
  scanTimer = setTimeout(() => {
    scanTimer = null;
    syncBodyTheme();
    scanVisibleTweets();
  }, 150);
}

async function bootstrap() {
  try {
    const res = await chrome.runtime.sendMessage({ type: "GET_SETTINGS" });
    if (res?.ok && res.settings) {
      settings = { ...DEFAULT_SETTINGS, ...res.settings };
    }
  } catch {
    settings = { ...DEFAULT_SETTINGS };
  }

  syncBodyTheme();
  updateHud();
  scanVisibleTweets();

  const observer = new MutationObserver(() => scheduleScan());
  observer.observe(document.body, { childList: true, subtree: true });

  // Also scan smoothly on scroll in case X's SPA reuses containers without DOM childList adds
  window.addEventListener("scroll", () => scheduleScan(), { passive: true });

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "sync") return;
    let changed = false;
    for (const [k, v] of Object.entries(changes)) {
      if (k in DEFAULT_SETTINGS) {
        settings[k] = v.newValue;
        changed = true;
      }
    }
    if (changed) {
      rerenderAll();
      updateHud();
    }
  });
}

bootstrap();
