# Amor Fati

**We want Yes-Sayers on the timeline.**

**Amor Fati** is an open-source, **100% local**, multilingual neural model trained on Google Colab GPU that scores every post on X (`x.com`) with a calibrated **Doom % (0–100%)**, highlights posts **Green / Yellow / Red** according to how doomerish they are, spotlights **Yes-Sayers**, or shields/hides doomposting completely — with zero cloud APIs, zero telemetry, and zero data ever leaving your browser.

- **Live Interactive Demo & Landing Page (runs real INT8 ONNX in your browser):** https://worms.io/amorfati/
- **Chrome / Brave / Edge Extension & Open Apache-2.0 Weights:** https://github.com/MarcoWorms/amorfati/releases/latest
- **Open Training Notebook in Google Colab:** https://colab.research.google.com/github/MarcoWorms/amorfati/blob/main/training/notebooks/train_amorfati_colab.ipynb

---

## Modes & Features

1. **Visual Doom % + Color Highlight Mode (Default)**
   - Injects a compact circular **Doom %** meter and bar on every post on `x.com` / `twitter.com` without hiding posts.
   - Highlights posts in real time across Lights Out, Dim, and Light X themes:
     - **Green (`0–34%`) — Clear / ✦ Yes-Sayer**: Builders, optimists, neutral news, constructive critique, gaming/sports banter, and empathy. High-agency Yes-Sayers earn a gold-emerald **✦ YES-SAYER** spotlight.
     - **Yellow (`35–64%`) — Mild Doom / Anxious**: Honest worry or stress without apocalyptic fatalism.
     - **Red (`65–100%`) — Doomposting**: Catastrophizing, blackpill nihilism, fearmongering, and bitter anti-hope cynicism.
   - Click any Doom % pill to inspect the **5 local neural axes** (`Catastrophizing`, `Fatalism & Nihilism`, `Fearmongering`, `Cynical Anti-Hope`, and `Yes-Sayer Energy`) + local inference latency in milliseconds.
2. **Shield Mode (Collapse + Peek)**
   - Collapses posts above your chosen threshold (default `65%`, configurable slider `35%–90%`) into a minimal Stoic bar (*"Amor Fati shielded an 89% doompost · Peek"*).
3. **Vanish Mode (Hide Completely)**
   - Removes high-doom posts from the timeline altogether.
4. **Floating Mode Pill + Live Popup Tester**
   - Switch between **Doom %**, **Shield**, and **Hide** directly on X via a minimal corner pill, or test any text in any language right inside the extension popup.

---

## How the Model Works

- **Student Backbone:** `jhu-clsp/mmBERT-small` (ModernBERT multilingual encoder supporting 1,800+ languages).
- **Teacher Distillation (Colab GPU):** `Qwen/Qwen2.5-7B-Instruct` labels real multilingual tweets (`cardiffnlp/tweet_sentiment_multilingual`, `tyqiangz/multilingual-sentiments`, `cardiffnlp/tweet_eval`, `zeroshot/twitter-financial-news-sentiment`) plus high-diversity synthetic X posts across **12 languages** (`en`, `pt`, `es`, `fr`, `de`, `it`, `ja`, `ko`, `zh`, `ar`, `hi`, `ru`), explicitly including **hard negatives** (*DOOM Eternal*, *MF DOOM*, neutral economic stats, personal grief, dev/sports banter, constructive criticism) and **Yes-Sayer / Amor Fati** posts.
- **Multi-Task Continuous Calibration:** Joint soft-target BCE + Huber regression loss for smooth continuous Doom % + 5 auxiliary signal heads + post-hoc temperature calibration (`T`) fit directly on the quantized ONNX logits.
- **Byte-Safe Vocab Pruning & Mixed-Precision QInt8 ONNX:** Prunes the 256k embedding matrix down to `38,000` tokens while keeping **all 256 UTF-8 byte-fallback tokens** (`<0x00>`–`<0xFF>`) so any script or emoji works without `<unk>`, quantized with per-channel signed `QInt8` (preserving ModernBERT's sensitive `/mlp/Wo/` GeGLU down-projections and linear heads in FP32 to prevent outlier clipping: **`82.99 MB`**, **`15.3 ms` p50 CPU latency**).
- **Privacy Guarantee:** Chrome Manifest V3 Offscreen Document + `onnxruntime-web` WASM with strict `connect-src 'self' blob:` CSP. Zero network requests during inference.

---

## Verified End-to-End INT8 ONNX Benchmarks

> Measured on the shipped INT8 ONNX weights with the exact JavaScript-parity pruned tokenizer.

<!-- BENCHMARKS_START -->
| Metric | Result |
| --- | --- |
| Mixed-Precision QInt8 ONNX Size | `82.99 MB` (`38,000` byte-safe vocab; 6 chunks on web, single file in extension) |
| CPU Inference Latency (p50 / p95) | `15.3 ms` / `19.8 ms` |
| Validation Continuous Spearman ρ / MAE | `0.8454` / `0.1060` (`402` stratified 12-language samples) |
| Validation Doom F1 / ROC-AUC | `0.8598` (`P 0.817 / R 0.908`) / `0.9562` |
| Validation Calibrated ECE / Temperature | `0.0247` / `T = 1.0434` |
| Validation 3-Band Accuracy (Green / Yellow / Red) | `80.85%` (`Macro F1 0.7617`) |
| **Held-Out 12-Language Stress Suite (78 Cases) — Exact 3-Band Acc** | **`93.6%`** |
| **Held-Out Doom Recall @65% (All 12 Languages)** | **`100.0%` (`34/34`)** |
| **Held-Out Borderline Yellow Calibration** | **`100.0%` (`10/10`)** |
| **Hard-Negative False Positive Rate (*DOOM Eternal*, *MF DOOM*, neutral news, grief, sports, fixes)** | **`0.0%` (`0/18`)** |
<!-- BENCHMARKS_END -->

Full model card, per-language metrics, and known limitations: [model_cards/amorfati-mmbert-small.md](model_cards/amorfati-mmbert-small.md).

---

## Install the Chrome Extension (30 Seconds)

Works on **Chrome, Brave, Edge, Arc, and Vivaldi**:

1. Download **`amorfati-chrome-extension.zip`** from [GitHub Releases](https://github.com/MarcoWorms/amorfati/releases/latest) and unzip it.
2. Open `chrome://extensions` and enable **Developer mode** (top right).
3. Click **Load unpacked** and select the unzipped folder.
4. Open [x.com](https://x.com) — every post lights up with its live **Doom %** and **Green / Yellow / Red** highlight!

---

## Local Development & Reproducibility

```bash
npm install
npm run models:download   # Fetches Apache-2.0 INT8 ONNX weights from GitHub Releases
npm test                  # Verifies 100% Python<->JS tokenizer & ONNX probability parity
npm run build             # Builds landing page + Chrome extension + release .zip
npm run dev               # Runs local landing page + live demo at http://localhost:5173
npm run deploy:ghpages    # Deploys to https://worms.io/amorfati/
```

To retrain from scratch on your own Google Colab GPU, open [training/notebooks/train_amorfati_colab.ipynb](training/notebooks/train_amorfati_colab.ipynb) or run the scripts in `training/scripts/`.

---

## License

Licensed under [Apache-2.0](LICENSE) (both source code and open ONNX weights).
