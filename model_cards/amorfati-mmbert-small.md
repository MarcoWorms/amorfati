# Model Card: `amorfati-mmBERT-small-int8`

## Overview

`amorfati-mmBERT-small-int8` is a compact, 100% local multilingual neural classifier that estimates how **doomerish** a social media post is on a calibrated continuous scale (**Doom %**, `0–100%`) along with **5 interpretable sub-signals**:

1. `catastrophizing` — apocalyptic collapse rhetoric (*"it's so over"*, *"society is collapsing"*)
2. `fatalism` — learned helplessness, blackpilling, nihilism (*"nothing matters"*, *"why even try"*)
3. `fearmongering` — panic induction, imminent doom hype
4. `cynical_rage` — bitter anti-hope cynicism mocking optimism
5. `yes_sayer` — high-agency builder energy, gratitude, Stoic resilience, *Amor Fati* spirit

## Architecture & Export

- **Base Backbone:** `jhu-clsp/mmBERT-small` (ModernBERT multilingual encoder)
- **Pooling & Heads:** Attention-masked mean pooling → LayerNorm → Dropout (`0.15`) → Linear(`1`, `doom_logit`) + Linear(`5`, `signals_logits`)
- **Vocabulary Pruning:** Byte-safe pruning from 256k tokens down to `38,000` tokens preserving all special tokens and all 256 UTF-8 byte-fallback tokens (`<0x00>`..`<0xFF>`), ensuring zero `<unk>` drops across emojis and any Unicode script.
- **Quantization:** Mixed-precision per-channel `QInt8` ONNX (`opset 17`) preserving ModernBERT's 22 GeGLU MLP down-projection (`/mlp/Wo/`) nodes and 2 classification heads in FP32 to avoid GeGLU activation-outlier degradation, with post-hoc temperature calibration (`T = 1.0434`) fit directly on quantized ONNX validation logits.

## Training Data & Distillation

Trained via knowledge distillation from `Qwen/Qwen2.5-7B-Instruct` on a Google Colab L4 GPU combining:
- **Real multilingual social posts** (`cardiffnlp/tweet_sentiment_multilingual`, `tyqiangz/multilingual-sentiments`, `cardiffnlp/tweet_eval`, `zeroshot/twitter-financial-news-sentiment`)
- **Diverse synthetic X/Twitter posts** across 12 languages (`en`, `pt`, `es`, `fr`, `de`, `it`, `ja`, `ko`, `zh`, `ar`, `hi`, `ru`) covering extreme doomposting, moderate gloom, borderline anxiety (Yellow zone), Yes-Sayers, and explicit hard negatives (*DOOM Eternal*, *MF DOOM*, neutral financial/macro news, personal grief, constructive problem-solving, sports/gaming/dev humor).
- Strict deduplication and hash-level exclusion of the entire held-out multilingual stress-test suite (`training/scripts/stress_suite.py`).

## Verified Benchmarks

<!-- MODEL_CARD_BENCHMARKS -->
### End-to-End Shipped ONNX Summary (`amorfati-mmBERT-small-int8`)
- **Size:** `82.99 MB` (`38,000` byte-safe vocab)
- **CPU Inference Latency:** `15.3 ms` p50 / `19.8 ms` p95
- **Training / Validation Split:** `3,645` train / `402` validation (`4,047` total across 12 languages: `1,646` Green, `877` Yellow, `1,524` Red; `812` real teacher-scored HF tweets + `3,235` balanced 12-language Qwen2.5-7B synthetic posts)
- **Validation ONNX Metrics:** Spearman ρ `0.8454` · MAE `0.1060` · ECE `0.0247` (`T = 1.0434`) · Doom F1 `0.8598` · ROC-AUC `0.9562` · 3-Band Accuracy `80.85%`
- **Held-Out 78-Case 12-Language Stress Suite (Zero Leakage):** Exact 3-Band Accuracy **`93.6%`** · Doom Recall @65% **`100.0%` (`34/34`)** · Yellow Band Calibration **`100.0%` (`10/10`)** · Hard-Negative False Positive Rate **`0.0%` (`0/18`)**

### Per-Language Validation Breakdown (`val.jsonl`, 402 samples)

| Language | Count | MAE | Spearman ρ | Doom F1 | 3-Band Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| German (`de`) | 27 | 0.0991 | 0.8034 | 0.9630 | 88.9% |
| Russian (`ru`) | 26 | 0.0954 | 0.7998 | 0.9565 | 92.3% |
| French (`fr`) | 27 | 0.0900 | 0.7485 | 0.8889 | 88.9% |
| Hindi (`hi`) | 15 | 0.1181 | 0.7964 | 0.8889 | 80.0% |
| Spanish (`es`) | 30 | 0.0760 | 0.8977 | 0.8750 | 83.3% |
| English (`en`) | 112 | 0.0974 | 0.6596 | 0.8667 | 83.0% |
| Japanese (`ja`) | 29 | 0.1190 | 0.7793 | 0.8571 | 75.9% |
| Portuguese (`pt`) | 29 | 0.1177 | 0.7571 | 0.8571 | 79.3% |
| Chinese (`zh`) | 26 | 0.0787 | 0.8578 | 0.8462 | 80.8% |
| Arabic (`ar`) | 27 | 0.1137 | 0.7521 | 0.8387 | 70.4% |
| Italian (`it`) | 28 | 0.1355 | 0.6902 | 0.8125 | 75.0% |
| Korean (`ko`) | 26 | 0.1654 | 0.6027 | 0.6316 | 65.4% |
<!-- MODEL_CARD_BENCHMARKS_END -->

## Intended Use & Limitations

- **Intended Use:** Client-side personal timeline curation on X (`x.com`) — visual Doom % awareness (Green / Yellow / Red highlights), Yes-Sayer spotlighting, or personal shielding/hiding of doomposting.
- **Not Intended For:** Platform moderation, automated censorship, mental-health diagnosis, or crisis detection.
- **Known Limitations:**
  - Deep irony or heavy thread context (e.g., a sarcastic quote tweet referencing an image meme with minimal text) may be scored literally from visible text alone.
  - Very short posts (`< 4` words) or image-only posts without alt text carry limited linguistic signal.
  - While the model inherits broad multilingual capacity from `mmBERT-small` and byte-fallback tokenization, strongest calibration is verified across the 12 core benchmark languages.

## License

Apache-2.0.
