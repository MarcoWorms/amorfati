"""Train the Amor Fati multilingual neural doomposting classifier on Colab GPU.

Backbone: jhu-clsp/mmBERT-small (ModernBERT multilingual encoder across 1,800+ languages)
Outputs:
  - doom_logit: calibrated continuous doom probability in [0, 1]
  - signals_logits (5): [catastrophizing, fatalism, fearmongering, cynical_rage, yes_sayer]

Uses soft-target distillation loss + Huber regression alignment + post-hoc temperature calibration
so Green (0-34%), Yellow (35-64%), and Red (65-100%) Doom % scores remain smoothly calibrated.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup


SIGNAL_IDS = ["catastrophizing", "fatalism", "fearmongering", "cynical_rage", "yes_sayer"]


class AmorFatiClassifier(nn.Module):
    def __init__(self, backbone_name: str, num_signals: int = len(SIGNAL_IDS), dropout: float = 0.15, for_export: bool = False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(backbone_name)
        if hasattr(self.config, "reference_compile"):
            self.config.reference_compile = False
        if hasattr(self.config, "use_cache"):
            self.config.use_cache = False
        load_kwargs = {"config": self.config}
        if for_export:
            self.config._attn_implementation = "eager"
            load_kwargs["attn_implementation"] = "eager"
            load_kwargs["torch_dtype"] = torch.float32
        self.encoder = AutoModel.from_pretrained(backbone_name, **load_kwargs)
        hidden = self.config.hidden_size
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.doom_head = nn.Linear(hidden, 1)
        self.signals_head = nn.Linear(hidden, num_signals)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = self.drop(self.norm(pooled))
        doom_logit = self.doom_head(pooled).squeeze(-1)
        signals_logits = self.signals_head(pooled)
        return doom_logit, signals_logits


class AmorFatiDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int = 192):
        self.rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        enc = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "doom_score": torch.tensor(float(row["doom_score"]), dtype=torch.float32),
            "signals": torch.tensor(row["signals"], dtype=torch.float32),
        }


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def band_id(score: float) -> int:
    if score >= 0.65:
        return 2  # red
    if score >= 0.35:
        return 1  # yellow
    return 0  # green


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(targets[mask])))
    return float(ece)


def evaluate_predictions(logits: np.ndarray, targets: np.ndarray, fit_temp: bool = True, temperature: float = 1.0) -> dict:
    if fit_temp:
        def brier_obj(t):
            p = sigmoid_np(logits / t)
            return float(np.mean((p - targets) ** 2))

        res = minimize_scalar(brier_obj, bounds=(0.5, 2.5), method="bounded")
        temperature = float(res.x)

    probs = sigmoid_np(logits / temperature)
    mae = float(np.mean(np.abs(probs - targets)))
    rmse = float(np.sqrt(np.mean((probs - targets) ** 2)))
    spearman = float(spearmanr(probs, targets).statistic)
    ece = compute_ece(probs, targets)

    # Binary doom (>= 0.65) metrics
    y_true_bin = (targets >= 0.65).astype(int)
    y_pred_bin = (probs >= 0.65).astype(int)
    f1_doom = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
    prec_doom = float(precision_score(y_true_bin, y_pred_bin, zero_division=0))
    rec_doom = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
    auc_doom = float(roc_auc_score(y_true_bin, probs)) if len(np.unique(y_true_bin)) > 1 else 0.0

    # 3-band (Green/Yellow/Red) Macro F1
    y_true_band = np.array([band_id(v) for v in targets])
    y_pred_band = np.array([band_id(v) for v in probs])
    band_macro_f1 = float(f1_score(y_true_band, y_pred_band, average="macro", zero_division=0))
    band_acc = float(np.mean(y_true_band == y_pred_band))

    return {
        "temperature": round(temperature, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "spearman": round(spearman, 4),
        "ece": round(ece, 4),
        "doom_f1": round(f1_doom, 4),
        "doom_precision": round(prec_doom, 4),
        "doom_recall": round(rec_doom, 4),
        "doom_auc": round(auc_doom, 4),
        "band_macro_f1": round(band_macro_f1, 4),
        "band_acc": round(band_acc, 4),
    }


@torch.inference_mode()
def run_eval(model, loader, device):
    model.eval()
    all_logits, all_targets, all_sig_preds, all_sig_targets = [], [], [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            doom_logit, sig_logits = model(input_ids, attention_mask)
        all_logits.append(doom_logit.float().cpu().numpy())
        all_targets.append(batch["doom_score"].numpy())
        all_sig_preds.append(torch.sigmoid(sig_logits.float()).cpu().numpy())
        all_sig_targets.append(batch["signals"].numpy())

    logits = np.concatenate(all_logits)
    targets = np.concatenate(all_targets)
    metrics = evaluate_predictions(logits, targets, fit_temp=True)
    sig_preds = np.concatenate(all_sig_preds)
    sig_targets = np.concatenate(all_sig_targets)
    metrics["signals_mae"] = round(float(np.mean(np.abs(sig_preds - sig_targets))), 4)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Amor Fati multilingual doomposting model")
    parser.add_argument("--backbone", default="jhu-clsp/mmBERT-small")
    parser.add_argument("--data-dir", type=Path, default=Path("/content/amorfati_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/amorfati_ckpt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    train_ds = AmorFatiDataset(args.data_dir / "train.jsonl", tokenizer, max_length=args.max_length)
    val_ds = AmorFatiDataset(args.data_dir / "val.jsonl", tokenizer, max_length=args.max_length)
    print(f"Dataset loaded: train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)

    model = AmorFatiClassifier(args.backbone).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.output_dir / "tokenizer")

    best_score = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            doom_target = batch["doom_score"].to(device, non_blocking=True)
            sig_target = batch["signals"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                doom_logit, sig_logits = model(input_ids, attention_mask)
                bce_doom = F.binary_cross_entropy_with_logits(doom_logit, doom_target)
                huber_doom = F.smooth_l1_loss(torch.sigmoid(doom_logit), doom_target, beta=0.05)
                bce_sig = F.binary_cross_entropy_with_logits(sig_logits, sig_target)
                loss = bce_doom + 0.45 * huber_doom + 0.40 * bce_sig

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(train_loader))
        val_metrics = run_eval(model, val_loader, device)
        composite = val_metrics["spearman"] * 0.45 + val_metrics["doom_f1"] * 0.35 + val_metrics["band_macro_f1"] * 0.20 - val_metrics["mae"] * 0.50
        row = {"epoch": epoch, "train_loss": round(avg_loss, 4), "composite": round(composite, 4), **val_metrics}
        history.append(row)
        print(
            f"Epoch {epoch}/{args.epochs} | loss={avg_loss:.4f} | MAE={val_metrics['mae']:.4f} | "
            f"Spearman={val_metrics['spearman']:.4f} | DoomF1={val_metrics['doom_f1']:.4f} | "
            f"BandF1={val_metrics['band_macro_f1']:.4f} | T={val_metrics['temperature']:.3f}"
        )

        if composite > best_score:
            best_score = composite
            torch.save(
                {
                    "backbone": args.backbone,
                    "max_length": args.max_length,
                    "signal_ids": SIGNAL_IDS,
                    "calibration": val_metrics,
                    "history": history,
                    "train_elapsed_sec": round(time.time() - t0, 1),
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                },
                args.output_dir / "best.pt",
            )
            print(f"  -> Saved new best checkpoint (composite={composite:.4f})")

    (args.output_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Training finished in {time.time() - t0:.1f}s. Best composite={best_score:.4f}")


if __name__ == "__main__":
    main()
