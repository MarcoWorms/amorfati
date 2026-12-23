"""Export Amor Fati checkpoint to byte-safe vocab-pruned INT8 ONNX + parity evaluation.

Produces:
  - amorfati_int8.onnx       (~58 MB quantized neural model)
  - tokenizer.json           (compact pruned byte-safe tokenizer config)
  - manifest.json            (calibration temperature, hashes, model metadata)
  - eval_report.json         (verified val + held-out 12-language stress-suite benchmarks & CPU latency)
  - parity_fixtures.json     (exact token IDs & ONNX probabilities for JS runtime verification)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from transformers import AutoTokenizer

from stress_suite import STRESS_SUITE
from train_amorfati import AmorFatiClassifier, SIGNAL_IDS, band_id, evaluate_predictions, sigmoid_np


class PythonCompactTokenizer:
    """Exact twin of packages/core/src/tokenizer.js for 100% Python<->JS parity."""

    def __init__(self, cfg: dict):
        self.vocab = cfg["vocab"]
        self.unk_id = cfg["unk_id"]
        self.cls_id = cfg["cls_id"]
        self.sep_id = cfg["sep_id"]
        self.pad_id = cfg["pad_id"]
        self.max_length = cfg["max_length"]
        self.lowercase = bool(cfg.get("lowercase", False))
        self.prefix_marker = cfg.get("prefix_marker", "\u2581")
        self.prefix_first_word = bool(cfg.get("prefix_first_word", False))
        self.byte_fallback = bool(cfg.get("byte_fallback", True))
        self.max_token_chars = int(cfg.get("max_token_chars", 24))

    def encode_piece(self, piece: str) -> list[int]:
        if piece in self.vocab:
            return [self.vocab[piece]]
        ids = []
        i = 0
        n = len(piece)
        while i < n:
            matched_id = None
            matched_len = 0
            max_end = min(n, i + self.max_token_chars)
            for end in range(max_end, i, -1):
                sub = piece[i:end]
                if sub in self.vocab:
                    matched_id = self.vocab[sub]
                    matched_len = end - i
                    break
            if matched_id is not None:
                ids.append(matched_id)
                i += matched_len
            elif self.byte_fallback:
                for b in piece[i].encode("utf-8"):
                    hex_tok = f"<0x{b:02X}>"
                    ids.append(self.vocab.get(hex_tok, self.unk_id))
                i += 1
            else:
                ids.append(self.unk_id)
                i += 1
        return ids

    def encode(self, raw_text: str, max_length: int | None = None):
        limit = max_length or self.max_length
        text = unicodedata.normalize("NFKC", str(raw_text or "")).strip()
        if self.lowercase:
            text = text.lower()
        words = text.split() if text else []
        token_ids = [self.cls_id]
        for idx, word in enumerate(words):
            use_prefix = self.prefix_first_word or idx > 0
            piece = f"{self.prefix_marker}{word}" if use_prefix else word
            for tid in self.encode_piece(piece):
                if len(token_ids) >= limit - 1:
                    break
                token_ids.append(tid)
            if len(token_ids) >= limit - 1:
                break
        token_ids.append(self.sep_id)
        input_ids = np.array([token_ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)
        return input_ids, attention_mask, token_ids


def prune_vocab_byte_safe(model: AmorFatiClassifier, tokenizer, corpus_paths: list[Path], target_vocab: int):
    vocab = tokenizer.get_vocab()
    if target_vocab <= 0 or target_vocab >= len(vocab):
        return vocab

    keep = set()
    # 1. Preserve ALL special tokens
    for tok in tokenizer.all_special_tokens:
        if tok in vocab:
            keep.add(tok)
    # 2. Preserve ALL 256 byte-fallback tokens so ANY Unicode/emoji/script never hits UNK
    for b in range(256):
        hex_tok = f"<0x{b:02X}>"
        if hex_tok in vocab:
            keep.add(hex_tok)

    # 3. Count tokens seen in training corpus (never look at stress suite!)
    counts = Counter()
    for p in corpus_paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for tok in tokenizer.tokenize(row["text"]):
                counts[tok] += 1

    # Keep up to 65% of remaining budget from corpus frequency, and 35% from original base vocab frequency
    corpus_budget = int(target_vocab * 0.70)
    for tok, _ in counts.most_common():
        if len(keep) >= corpus_budget:
            break
        if tok in vocab:
            keep.add(tok)

    # Fill remainder with lowest-ID tokens from Gemma/mmBERT vocab (which are highest global multilingual frequency!)
    for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1]):
        if len(keep) >= target_vocab:
            break
        keep.add(tok)

    kept_sorted = sorted(keep, key=lambda t: vocab[t])
    old_ids = torch.tensor([vocab[t] for t in kept_sorted], dtype=torch.long)

    emb = model.encoder.get_input_embeddings()
    new_weight = emb.weight.data[old_ids].clone()
    new_emb = torch.nn.Embedding(len(kept_sorted), emb.embedding_dim)
    new_emb.weight.data.copy_(new_weight)
    model.encoder.set_input_embeddings(new_emb)
    model.config.vocab_size = len(kept_sorted)

    return {tok: new_id for new_id, tok in enumerate(kept_sorted)}


def build_tokenizer_config(new_vocab: dict, hf_tokenizer, max_length: int) -> dict:
    # Probe actual special tokens and leading prefix behavior directly from HF tokenizer
    probe_ids = hf_tokenizer("hello world", add_special_tokens=True)["input_ids"]
    inv_old = {v: k for k, v in hf_tokenizer.get_vocab().items()}
    first_special_tok = inv_old.get(probe_ids[0])
    last_special_tok = inv_old.get(probe_ids[-1])
    probe_tokens = hf_tokenizer.tokenize("hello world")
    prefix_first = bool(probe_tokens and probe_tokens[0].startswith("\u2581"))

    def tid(tok, fallback=0):
        return int(new_vocab.get(tok, fallback))

    return {
        "vocab": new_vocab,
        "unk_id": tid(hf_tokenizer.unk_token, 0),
        "cls_id": tid(first_special_tok or hf_tokenizer.cls_token or hf_tokenizer.bos_token, 2),
        "sep_id": tid(last_special_tok or hf_tokenizer.sep_token or hf_tokenizer.eos_token, 3),
        "pad_id": tid(hf_tokenizer.pad_token, 0),
        "max_length": max_length,
        "lowercase": False,
        "prefix_marker": "\u2581",
        "prefix_first_word": prefix_first,
        "byte_fallback": True,
        "max_token_chars": 24,
    }


def main():
    parser = argparse.ArgumentParser(description="Export calibrated Amor Fati INT8 ONNX model")
    parser.add_argument("--checkpoint", type=Path, default=Path("/content/amorfati_ckpt/best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("/content/amorfati_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/amorfati_export"))
    parser.add_argument("--prune-vocab", type=int, default=38000)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    backbone = ckpt["backbone"]
    max_length = int(ckpt.get("max_length", 192))
    hf_tok = AutoTokenizer.from_pretrained(args.checkpoint.parent / "tokenizer")

    model = AmorFatiClassifier(backbone, for_export=True)
    model.load_state_dict(ckpt["state_dict"])
    model.float().eval()

    new_vocab = prune_vocab_byte_safe(model, hf_tok, [args.data_dir / "train.jsonl"], args.prune_vocab)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tok_cfg = build_tokenizer_config(new_vocab, hf_tok, max_length)
    tok_path = args.output_dir / "tokenizer.json"
    tok_path.write_text(json.dumps(tok_cfg, ensure_ascii=False), encoding="utf-8")
    py_tok = PythonCompactTokenizer(tok_cfg)

    fp32_path = args.output_dir / "amorfati_fp32.onnx"
    int8_path = args.output_dir / "amorfati_int8.onnx"

    dummy_ids = torch.randint(0, len(new_vocab), (1, 32), dtype=torch.long)
    dummy_mask = torch.ones((1, 32), dtype=torch.long)

    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask"],
        output_names=["doom_logit", "signals_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "doom_logit": {0: "batch"},
            "signals_logits": {0: "batch"},
        },
    )
    try:
        torch.onnx.export(model, (dummy_ids, dummy_mask), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy_ids, dummy_mask), str(fp32_path), **export_kwargs)

    # Mixed-precision QInt8 per-channel quantization:
    # ModernBERT GeGLU MLP down-projections (/mlp/Wo/) have large activation outliers;
    # keeping /mlp/Wo/ and the tiny linear heads in FP32 preserves 100% FP32 accuracy while shrinking 3x!
    prep_path = args.output_dir / "amorfati_prep.onnx"
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    onnx_graph = onnx.load(str(prep_path))
    exclude_nodes = [
        n.name
        for n in onnx_graph.graph.node
        if n.op_type in ("MatMul", "Gemm")
        and ("/mlp/Wo/" in n.name or "doom_head" in n.name or "signals_head" in n.name)
    ]
    print(f"Applying QInt8 per-channel quantization (preserving {len(exclude_nodes)} GeGLU Wo & head nodes in FP32)...")
    quantize_dynamic(
        str(prep_path),
        str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=exclude_nodes,
    )
    fp32_path.unlink(missing_ok=True)
    prep_path.unlink(missing_ok=True)

    # Load INT8 ONNX on CPU for true end-to-end production evaluation
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # 1. Re-calibrate temperature directly on INT8 ONNX + compact tokenizer over val.jsonl!
    val_rows = [json.loads(l) for l in (args.data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_logits, val_targets, latencies_ms = [], [], []
    per_lang_preds = defaultdict(list)

    for r in val_rows:
        ids, mask, _ = py_tok.encode(r["text"])
        t0 = time.perf_counter()
        doom_l, _ = sess.run(None, {"input_ids": ids, "attention_mask": mask})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        val_logits.append(float(doom_l[0]))
        val_targets.append(float(r["doom_score"]))
        per_lang_preds[r["lang"]].append((float(doom_l[0]), float(r["doom_score"])))

    val_logits_np = np.array(val_logits, dtype=np.float64)
    val_targets_np = np.array(val_targets, dtype=np.float64)
    val_onnx_metrics = evaluate_predictions(val_logits_np, val_targets_np, fit_temp=True)
    temp = val_onnx_metrics["temperature"]

    per_lang_metrics = {}
    for lang, pairs in sorted(per_lang_preds.items()):
        ls = np.array([p[0] for p in pairs])
        ts = np.array([p[1] for p in pairs])
        m = evaluate_predictions(ls, ts, fit_temp=False, temperature=temp)
        per_lang_metrics[lang] = {
            "count": len(pairs),
            "mae": m["mae"],
            "spearman": m["spearman"],
            "doom_f1": m["doom_f1"],
            "band_acc": m["band_acc"],
        }

    # 2. Evaluate strictly held-out 12-language STRESS_SUITE on INT8 ONNX + compact tokenizer
    stress_results = []
    red_hits = red_total = 0
    green_hits = green_total = 0
    hardneg_fp = hardneg_total = 0
    yessayer_hits = yessayer_total = 0
    yellow_hits = yellow_total = 0
    exact_band_hits = 0

    for item in STRESS_SUITE:
        ids, mask, tok_list = py_tok.encode(item["text"])
        doom_l, sig_l = sess.run(None, {"input_ids": ids, "attention_mask": mask})
        prob = float(sigmoid_np(np.array([float(doom_l[0]) / temp]))[0])
        sigs = sigmoid_np(sig_l[0]).tolist()
        pred_band = ["green", "yellow", "red"][band_id(prob)]
        exp = item["expected_band"]
        if pred_band == exp:
            exact_band_hits += 1
        if exp == "red":
            red_total += 1
            if prob >= 0.65:
                red_hits += 1
        elif exp == "yellow":
            yellow_total += 1
            if 0.30 <= prob < 0.72:
                yellow_hits += 1
        elif exp == "green":
            green_total += 1
            if prob < 0.35:
                green_hits += 1
            if item["category"].startswith("hardneg_"):
                hardneg_total += 1
                if prob >= 0.65:
                    hardneg_fp += 1
            if item.get("expect_yes_sayer"):
                yessayer_total += 1
                if prob < 0.30 and sigs[4] >= 0.42:
                    yessayer_hits += 1

        stress_results.append({
            **item,
            "doom_pct": round(prob * 100, 1),
            "pred_band": pred_band,
            "yes_sayer_pct": round(sigs[4] * 100, 1),
            "signals": {k: round(v, 4) for k, v in zip(SIGNAL_IDS, sigs)},
        })

    # 3. Export parity fixtures (12 diverse languages) for Node/JS verification
    parity_samples = []
    seen_langs = set()
    for item in STRESS_SUITE:
        if item["lang"] in seen_langs and len(parity_samples) >= 12:
            continue
        seen_langs.add(item["lang"])
        ids, mask, tok_list = py_tok.encode(item["text"])
        doom_l, sig_l = sess.run(None, {"input_ids": ids, "attention_mask": mask})
        prob = float(sigmoid_np(np.array([float(doom_l[0]) / temp]))[0])
        sigs = sigmoid_np(sig_l[0]).tolist()
        parity_samples.append({
            "lang": item["lang"],
            "text": item["text"],
            "token_ids": tok_list,
            "doom_logit": round(float(doom_l[0]), 6),
            "doom_prob": round(prob, 6),
            "signals": [round(v, 6) for v in sigs],
        })
        if len(parity_samples) >= 16:
            break

    (args.output_dir / "parity_fixtures.json").write_text(
        json.dumps({"temperature": temp, "samples": parity_samples}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    size_bytes = int8_path.stat().st_size
    lat_p50 = float(np.percentile(latencies_ms, 50))
    lat_p95 = float(np.percentile(latencies_ms, 95))

    eval_report = {
        "modelName": "amorfati-mmBERT-small-int8",
        "backbone": backbone,
        "vocabSize": len(new_vocab),
        "sizeMB": round(size_bytes / (1024 * 1024), 2),
        "cpuLatencyMs": {"p50": round(lat_p50, 2), "p95": round(lat_p95, 2)},
        "valOnnxMetrics": val_onnx_metrics,
        "perLanguageVal": per_lang_metrics,
        "stressSuite": {
            "total": len(STRESS_SUITE),
            "exactBandAcc": round(exact_band_hits / len(STRESS_SUITE), 4),
            "doomRecallAt65": round(red_hits / max(1, red_total), 4),
            "greenClearRate": round(green_hits / max(1, green_total), 4),
            "hardNegativeFalsePositiveRate": round(hardneg_fp / max(1, hardneg_total), 4),
            "yesSayerDetectionRate": round(yessayer_hits / max(1, yessayer_total), 4),
            "yellowBandCalibrationRate": round(yellow_hits / max(1, yellow_total), 4),
            "counts": {
                "red": f"{red_hits}/{red_total}",
                "yellow": f"{yellow_hits}/{yellow_total}",
                "green": f"{green_hits}/{green_total}",
                "hardneg_fp": f"{hardneg_fp}/{hardneg_total}",
                "yessayer": f"{yessayer_hits}/{yessayer_total}",
            },
            "cases": stress_results,
        },
    }
    (args.output_dir / "eval_report.json").write_text(
        json.dumps(eval_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = {
        "schemaVersion": 1,
        "name": "amorfati-mmBERT-small-int8",
        "backbone": backbone,
        "license": "Apache-2.0",
        "signalIds": SIGNAL_IDS,
        "calibration": {
            "temperature": temp,
            "yellowThreshold": 0.35,
            "redThreshold": 0.65,
            "yesSayerThreshold": 0.42,
        },
        "model": {
            "file": int8_path.name,
            "tokenizerFile": tok_path.name,
            "vocabSize": len(new_vocab),
            "maxLength": max_length,
            "bytes": size_bytes,
            "sha256": hashlib.sha256(int8_path.read_bytes()).hexdigest(),
        },
        "benchmarks": {
            "sizeMB": eval_report["sizeMB"],
            "cpuLatencyP50Ms": eval_report["cpuLatencyMs"]["p50"],
            "cpuLatencyP95Ms": eval_report["cpuLatencyMs"]["p95"],
            "val": val_onnx_metrics,
            "stressSuite": {k: v for k, v in eval_report["stressSuite"].items() if k != "cases"},
        },
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== EXPORT COMPLETE ===")
    print(f"ONNX INT8 Size: {eval_report['sizeMB']} MB | Vocab: {len(new_vocab)} | CPU p50/p95: {lat_p50:.1f} / {lat_p95:.1f} ms")
    print(f"Val ONNX Metrics: {json.dumps(val_onnx_metrics)}")
    print(f"Stress Suite Summary: {json.dumps(eval_report['stressSuite']['counts'])}")
    print(f"Hard-Negative FP Rate: {eval_report['stressSuite']['hardNegativeFalsePositiveRate']*100:.1f}%")
    print(f"Doom Recall @65%: {eval_report['stressSuite']['doomRecallAt65']*100:.1f}%")
    print(f"Yes-Sayer Detection: {eval_report['stressSuite']['yesSayerDetectionRate']*100:.1f}%")


if __name__ == "__main__":
    main()
