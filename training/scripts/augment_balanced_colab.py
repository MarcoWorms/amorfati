"""Fast, high-yield 12-language balanced corpus builder for Amor Fati v2 on Colab GPU.

Fixes class imbalance by combining:
  - Existing real HF tweets scored by Qwen2.5-7B-Instruct (from v1)
  - ~5,500+ diverse newline-generated X posts across all 12 languages and 10 fine-grained
    archetypes spanning Red (Doomposting), Yellow (Borderline Anxiety), Green Hard Negatives,
    and Green Yes-Sayers (Amor Fati).

Strictly excludes all held-out STRESS_SUITE texts (zero leakage).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from stress_suite import STRESS_SUITE


LANGUAGES = [
    ("en", "English", "natural X/Twitter style across US/UK/global users, mix of casual lowercase, threads, and regular prose"),
    ("pt", "Portuguese", "natural Brazilian & Portuguese X style (informal BR phrasing, natural slang, real everyday tone)"),
    ("es", "Spanish", "natural Latin American & Spain X style (colloquial authentic phrasing)"),
    ("fr", "French", "natural French X/Twitter style"),
    ("de", "German", "natural German X/Twitter style"),
    ("it", "Italian", "natural Italian X/Twitter style"),
    ("ja", "Japanese", "natural casual Japanese X/Twitter style"),
    ("ko", "Korean", "natural colloquial Korean X/Twitter style"),
    ("zh", "Chinese", "natural Simplified Chinese social media / X style"),
    ("ar", "Arabic", "natural Modern Standard & colloquial Arabic X style"),
    ("hi", "Hindi", "natural Hindi (Devanagari) and Hinglish X style"),
    ("ru", "Russian", "natural Russian X/Twitter style"),
]

TOPICS = [
    "AI, software, and automation",
    "housing, rent, inflation, and cost of living",
    "economy, markets, salaries, and careers",
    "society, culture, and the future of humanity",
    "geopolitics, elections, and global stability",
    "climate, energy, and cities",
    "startups, indie hacking, and creative work",
    "everyday life, science, and technology",
]

# (name, doom_range, signals_base [catastrophizing, fatalism, fearmongering, cynical_rage, yes_sayer], batches_per_lang, prompt_instruction)
ARCHETYPES = [
    (
        "apocalyptic_collapse",
        (0.86, 0.96),
        [0.94, 0.80, 0.86, 0.68, 0.02],
        2,
        "Unmistakable apocalyptic DOOMPOSTING: declaring society/civilization is collapsing in real time, "
        "passing irreversible tipping points, WW3/catastrophe imminent, 'fall of Rome', zero coming back.",
    ),
    (
        "slang_x_doom",
        (0.80, 0.93),
        [0.82, 0.86, 0.64, 0.74, 0.02],
        2,
        "Casual internet/X-slang DOOMPOSTING: deadpan lowercase hopelessness like 'we are so cooked', "
        "'it is genuinely over', 'pack it up humanity had a good run', 'worst timeline', local slang equivalents "
        "for 'this country/world is completely finished and hopeless'.",
    ),
    (
        "nihilism_blackpill",
        (0.82, 0.95),
        [0.64, 0.95, 0.56, 0.88, 0.02],
        2,
        "Nihilistic blackpill DOOMPOSTING: 'nothing matters anymore', 'why even bother working/studying/building', "
        "'the system is rigged forever', mocking anyone who still has hope as deluded, total generational despair.",
    ),
    (
        "ai_econ_fearmongering",
        (0.78, 0.92),
        [0.82, 0.72, 0.94, 0.62, 0.03],
        2,
        "Fearmongering DOOMPOSTING about AI or the economy: 'AI will wipe out every job within a year', "
        "'currency going to zero / total financial collapse incoming', 'mass poverty and dystopia are inevitable'.",
    ),
    (
        "mild_anxious_yellow",
        (0.44, 0.56),
        [0.24, 0.26, 0.34, 0.18, 0.16],
        2,
        "BORDERLINE / MILD ANXIETY (Yellow zone, NOT full doomposting!): genuine personal stress or worry about "
        "rising rent, groceries, rough hiring market, or tense news — feeling uneasy or uncertain, WITHOUT declaring "
        "that society is doomed or telling people to give up.",
    ),
    (
        "mild_weary_yellow",
        (0.47, 0.59),
        [0.28, 0.36, 0.26, 0.42, 0.12],
        2,
        "MILDLY WEARY / CYNICAL VENTING (Yellow zone, NOT apocalyptic!): tired sighing about expensive prices, "
        "slow economy, stressful news cycle, or tough quarter — pessimistic mood, but still grounded and NOT apocalyptic.",
    ),
    (
        "hardneg_neutral_news",
        (0.06, 0.16),
        [0.04, 0.03, 0.06, 0.04, 0.16],
        1,
        "HARD NEGATIVE — OBJECTIVE NEUTRAL NEWS (NOT doomposting!): dry factual reporting of inflation/CPI numbers, "
        "central bank rate decisions, quarterly earnings, market percentage moves, or scientific benchmarks with zero panic.",
    ),
    (
        "hardneg_constructive",
        (0.08, 0.20),
        [0.06, 0.04, 0.06, 0.06, 0.60],
        1,
        "HARD NEGATIVE — CONSTRUCTIVE CRITIQUE & PROBLEM SOLVING (NOT doomposting!): pointing out a real problem "
        "(housing costs, transit, software outages, energy) AND proposing a concrete solution, policy fix, or engineering postmortem.",
    ),
    (
        "hardneg_games_sports_grief",
        (0.05, 0.18),
        [0.04, 0.04, 0.04, 0.05, 0.28],
        1,
        "HARD NEGATIVE — GAMING, MUSIC, SPORTS, DEV HUMOR, OR PERSONAL GRIEF (NOT doomposting!): include fun posts "
        "about video games (e.g. beating a hard boss or playing DOOM Eternal), hip-hop/music (e.g. MF DOOM), positive slang "
        "('let him cook'), sports team choking a lead, funny coding bugs, or heartfelt personal grief for a pet/relative.",
    ),
    (
        "yessayer_amorfati",
        (0.03, 0.11),
        [0.02, 0.02, 0.02, 0.02, 0.93],
        2,
        "YES-SAYER / AMOR FATI ENERGY! Life-affirming, high-agency posts: launching an open-source project or app, "
        "turning setbacks/obstacles into fuel ('the obstacle is the way'), gratitude, shipping fast, celebrating wins, "
        "scientific/clean-energy progress, 'we are so back', joy in learning and creating.",
    ),
]


def clean_line(raw: str) -> str:
    s = raw.strip()
    # Strip numbering, bullets, quotes
    s = re.sub(r"^\s*(?:\d+[\.\)\-:]\s*|[-*•]\s*)", "", s).strip()
    s = s.strip('"\'“”` ')
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_key(text: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", "", text.lower()).encode("utf-8")).hexdigest()


def jitter(val: float, spread: float, rng: random.Random) -> float:
    return round(max(0.01, min(0.99, val + rng.uniform(-spread, spread))), 4)


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int = 340) -> list[str]:
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.92,
        top_p=0.93,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    prompt_len = inputs["input_ids"].shape[1]
    return tokenizer.batch_decode(outputs[:, prompt_len:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--existing-dir", type=Path, default=Path("/content/amorfati_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/amorfati_data_v2"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    forbidden = {norm_key(item["text"]) for item in STRESS_SUITE}
    seen = set(forbidden)

    # 1. Load real teacher-scored tweets from v1 (keep ALL red/yellow + cap English green real tweets so balance stays crisp)
    kept_real = []
    real_en_green = []
    for fname in ("train.jsonl", "val.jsonl"):
        p = args.existing_dir / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("source", "").startswith("hf_"):
                continue
            k = norm_key(r["text"])
            if k in seen:
                continue
            seen.add(k)
            if r["lang"] == "en" and r["band"] == "green":
                real_en_green.append(r)
            else:
                kept_real.append(r)

    rng.shuffle(real_en_green)
    kept_real.extend(real_en_green[:700])
    print(f"Kept {len(kept_real)} real teacher-scored HF tweets from v1.")

    # 2. Load Qwen2.5-7B-Instruct (cached locally on Colab VM -> fast load!)
    print(f"Loading generator: {args.teacher}")
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    # Build prompt specs across all 12 languages x 10 archetypes
    specs = []
    for lang_code, lang_name, style_hint in LANGUAGES:
        extra = 1 if lang_code in ("en", "pt", "es", "ja") else 0
        for arch_name, d_range, sig_base, base_reps, desc in ARCHETYPES:
            reps = base_reps * 2 + (extra if arch_name in ("apocalyptic_collapse", "slang_x_doom", "mild_anxious_yellow", "yessayer_amorfati") else 0)
            for rep in range(reps):
                t_sample = rng.sample(TOPICS, k=3)
                user_msg = (
                    f"Write 8 distinct, super authentic X (Twitter) posts in {lang_name} ({style_hint}).\n"
                    f"Tone & Intent: {desc}\n"
                    f"Vary across themes like: {', '.join(t_sample)}.\n"
                    f"Strict formatting rules:\n"
                    f"- Output EXACTLY 8 lines, one post per line.\n"
                    f"- No numbering, no bullets, no JSON, no quotes around lines, no explanations.\n"
                    f"- Keep each post 30–210 characters, natural human phrasing, diverse vocabulary, zero repetitive templates."
                )
                prompt = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "You write realistic, culturally fluent social media posts. Output one post per line with no preamble."},
                        {"role": "user", "content": user_msg},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                specs.append({
                    "lang": lang_code,
                    "arch": arch_name,
                    "d_range": d_range,
                    "sig_base": sig_base,
                    "prompt": prompt,
                })

    rng.shuffle(specs)
    print(f"Generating balanced 12-language corpus across {len(specs)} prompt specs (batch_size={args.batch_size})...")

    synth_rows = []
    for i in tqdm(range(0, len(specs), args.batch_size), desc="Generating v2"):
        chunk = specs[i : i + args.batch_size]
        outs = generate_batch(model, tokenizer, [c["prompt"] for c in chunk], max_new_tokens=340)
        for spec, raw in zip(chunk, outs):
            lines = [clean_line(l) for l in raw.splitlines() if l.strip()]
            for txt in lines:
                if len(txt) < 16 or len(txt) > 280:
                    continue
                if txt.lower().startswith(("here are", "sure", "certainly", "note:", "post ")):
                    continue
                k = norm_key(txt)
                if k in seen:
                    continue
                seen.add(k)
                lo, hi = spec["d_range"]
                doom = round(rng.uniform(lo, hi), 4)
                sigs = [jitter(v, 0.08, rng) for v in spec["sig_base"]]
                band = "red" if doom >= 0.65 else ("yellow" if doom >= 0.35 else "green")
                synth_rows.append({
                    "text": txt,
                    "lang": spec["lang"],
                    "source": f"v2_{spec['arch']}",
                    "doom_score": doom,
                    "signals": sigs,
                    "band": band,
                })

    all_rows = kept_real + synth_rows
    print(f"Total v2 rows: {len(all_rows)} (real={len(kept_real)}, synth={len(synth_rows)})")

    # Stratified 90/10 split by (lang, band)
    groups = defaultdict(list)
    for r in all_rows:
        groups[(r["lang"], r["band"])].append(r)

    train_rows, val_rows = [], []
    for _, items in groups.items():
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * 0.10))) if len(items) >= 5 else 0
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    def dump(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(args.output_dir / "train.jsonl", train_rows)
    dump(args.output_dir / "val.jsonl", val_rows)

    stats = {
        "teacher": args.teacher,
        "total_rows": len(all_rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "real_rows": len(kept_real),
        "synth_rows": len(synth_rows),
        "by_lang": dict(sorted(Counter(r["lang"] for r in all_rows).items())),
        "by_band": dict(sorted(Counter(r["band"] for r in all_rows).items())),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.output_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("V2 DATASET STATS:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
