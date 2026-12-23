import * as ort from "onnxruntime-web/wasm";
import { normalizeTweetText, hashTweetText } from "./normalize.js";
import { DEFAULT_CALIBRATION, interpretPrediction } from "./taxonomy.js";
import { CompactSubwordTokenizer } from "./tokenizer.js";

function configureOrt(wasmPaths, numThreads) {
  if (wasmPaths) {
    ort.env.wasm.wasmPaths = wasmPaths;
  }
  const canThread = typeof crossOriginIsolated !== "undefined" && crossOriginIsolated;
  ort.env.wasm.numThreads = numThreads ?? (canThread ? Math.min(4, navigator.hardwareConcurrency || 2) : 1);
  ort.env.wasm.proxy = false;
}

async function fetchAssembledBytes(baseUrl, modelMeta, onProgress) {
  const parts = Array.isArray(modelMeta.parts) && modelMeta.parts.length > 0
    ? modelMeta.parts
    : [modelMeta.file];
  const expectedBytes = Number(modelMeta.bytes) || 0;
  const chunks = [];
  let loaded = 0;

  for (let i = 0; i < parts.length; i++) {
    const res = await fetch(`${baseUrl}${parts[i]}`);
    if (!res.ok) {
      throw new Error(`Failed to fetch model chunk ${parts[i]} (HTTP ${res.status})`);
    }
    const buf = new Uint8Array(await res.arrayBuffer());
    chunks.push(buf);
    loaded += buf.byteLength;
    if (onProgress) {
      const percent = expectedBytes > 0
        ? Math.min(100, Math.round((loaded / expectedBytes) * 100))
        : Math.round(((i + 1) / parts.length) * 100);
      onProgress({ phase: "download", loaded, total: expectedBytes || loaded, percent });
    }
  }

  if (chunks.length === 1) return chunks[0];
  const total = chunks.reduce((acc, c) => acc + c.byteLength, 0);
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return merged;
}

export class AmorFatiEngine {
  constructor(options = {}) {
    this.modelsBaseUrl = options.modelsBaseUrl ?? "./models/";
    this.wasmPaths = options.wasmPaths ?? "./ort/";
    this.onProgress = options.onProgress ?? null;
    this.cacheHooks = options.cacheHooks ?? null;
    this.maxCacheEntries = options.maxCacheEntries ?? 1200;
    this.manifest = null;
    this.calibration = { ...DEFAULT_CALIBRATION };
    this.session = null;
    this.tokenizer = null;
    this.ready = false;
    this.initPromise = null;
    this.scoreCache = new Map();
    this.runQueue = Promise.resolve();
    this.lastError = null;
  }

  async init() {
    if (this.ready) return this.getStatus();
    if (this.initPromise) return this.initPromise;

    this.initPromise = this._initInternal();
    try {
      return await this.initPromise;
    } catch (err) {
      this.initPromise = null;
      throw err;
    }
  }

  async _initInternal() {
    configureOrt(this.wasmPaths);
    this.onProgress?.({ phase: "manifest", percent: 2 });

    const manifestRes = await fetch(`${this.modelsBaseUrl}manifest.json`, { cache: "no-store" });
    if (!manifestRes.ok) {
      throw new Error(`Could not load model manifest (HTTP ${manifestRes.status})`);
    }
    this.manifest = await manifestRes.json();
    this.calibration = { ...DEFAULT_CALIBRATION, ...(this.manifest.calibration || {}) };

    const modelMeta = this.manifest.model;
    const tokRes = await fetch(`${this.modelsBaseUrl}${modelMeta.tokenizerFile}`);
    if (!tokRes.ok) {
      throw new Error(`Could not load tokenizer (HTTP ${tokRes.status})`);
    }
    const tokCfg = await tokRes.json();
    this.tokenizer = new CompactSubwordTokenizer(tokCfg);

    const cacheKey = `amorfati:${modelMeta.sha256 || modelMeta.file}`;
    let modelBytes = null;
    if (this.cacheHooks?.get) {
      try {
        modelBytes = await this.cacheHooks.get(cacheKey);
        if (modelBytes) {
          this.onProgress?.({ phase: "cache_hit", percent: 90, cached: true });
        }
      } catch {
        modelBytes = null;
      }
    }

    if (!modelBytes) {
      modelBytes = await fetchAssembledBytes(this.modelsBaseUrl, modelMeta, this.onProgress);
      if (this.cacheHooks?.set) {
        try {
          await this.cacheHooks.set(cacheKey, modelBytes);
        } catch {
          // Ignore quota errors gracefully
        }
      }
    }

    this.onProgress?.({ phase: "compile", percent: 95 });
    this.session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    // Warm up one tiny pass so first user-visible tweet is instant
    const warm = this.tokenizer.encode("amor fati");
    await this.session.run({
      input_ids: new ort.Tensor("int64", warm.inputIds, [1, warm.length]),
      attention_mask: new ort.Tensor("int64", warm.attentionMask, [1, warm.length]),
    });

    this.ready = true;
    this.lastError = null;
    this.onProgress?.({ phase: "ready", percent: 100 });
    return this.getStatus();
  }

  getStatus() {
    return {
      ready: this.ready,
      modelName: this.manifest?.name || "amorfati-mmBERT-small-int8",
      vocabSize: this.manifest?.model?.vocabSize || 0,
      bytes: this.manifest?.model?.bytes || 0,
      temperature: this.calibration.temperature,
      cacheSize: this.scoreCache.size,
      lastError: this.lastError,
    };
  }

  /**
   * Score a single X post text locally. Serialized cleanly through runQueue
   * so concurrent DOM scroll bursts never collide on ORT WASM sessions.
   */
  async scoreText(rawText, overrideThresholds = null) {
    const cleaned = normalizeTweetText(rawText);
    if (!cleaned || cleaned.length < 3) {
      return {
        text: cleaned,
        doomProb: 0,
        doomPct: 0,
        band: "green",
        isYesSayer: false,
        verdictLabel: "Clear",
        signals: {
          catastrophizing: 0,
          fatalism: 0,
          fearmongering: 0,
          cynical_rage: 0,
          yes_sayer: 0,
        },
        latencyMs: 0,
        cached: true,
      };
    }

    const key = hashTweetText(cleaned);
    const cached = this.scoreCache.get(key);
    if (cached && !overrideThresholds) {
      return { ...cached, cached: true, latencyMs: 0 };
    }

    if (!this.ready) {
      await this.init();
    }

    const runTask = async () => {
      const t0 = performance.now();
      const enc = this.tokenizer.encode(cleaned);
      const feeds = {
        input_ids: new ort.Tensor("int64", enc.inputIds, [1, enc.length]),
        attention_mask: new ort.Tensor("int64", enc.attentionMask, [1, enc.length]),
      };
      const out = await this.session.run(feeds);
      const doomLogit = Number(out.doom_logit.data[0]);
      const sigData = Array.from(out.signals_logits.data);
      const latencyMs = Math.round((performance.now() - t0) * 10) / 10;

      const cal = overrideThresholds
        ? { ...this.calibration, ...overrideThresholds }
        : this.calibration;
      const parsed = interpretPrediction(doomLogit, sigData, cal);
      const result = {
        text: cleaned,
        ...parsed,
        doomLogit,
        latencyMs,
        cached: false,
      };

      if (!overrideThresholds) {
        if (this.scoreCache.size >= this.maxCacheEntries) {
          const oldestKey = this.scoreCache.keys().next().value;
          this.scoreCache.delete(oldestKey);
        }
        this.scoreCache.set(key, result);
      }
      return result;
    };

    const next = this.runQueue.then(runTask, runTask);
    this.runQueue = next.catch(() => {});
    return next;
  }
}
