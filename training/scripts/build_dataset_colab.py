"""Build the Amor Fati multilingual doomposting dataset on Colab GPU.

Combines:
1. Real multilingual tweets from public Hugging Face datasets
   (cardiffnlp/tweet_sentiment_multilingual across 8 languages + tweet_eval)
   relabeled with Qwen2.5-7B-Instruct into calibrated continuous Doom % + 5 signals.
2. High-diversity synthetic X/Twitter posts across 12 languages and 5 archetypes
   (hard doom, moderate doom, borderline anxious, hard non-doom negatives, Yes-Sayers)
   generated and consistency-scored by Qwen2.5-7B-Instruct.

Outputs:
  data_dir/train.jsonl
  data_dir/val.jsonl
  data_dir/dataset_stats.json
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
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from stress_suite import STRESS_SUITE


LANGUAGES = [
    ("en", "English", "US/UK/global X slang, threads, tech/culture/daily posts"),
    ("pt", "Portuguese", "Brazilian and European Portuguese X style (informal BR slang, abbreviations like pq/vc/tá, natural everyday posts)"),
    ("es", "Spanish", "Latin American and Spain X style (informal natural slang across MX/AR/CO/ES)"),
    ("fr", "French", "Natural French X/Twitter style"),
    ("de", "German", "Natural German X/Twitter style"),
    ("it", "Italian", "Natural Italian X/Twitter style"),
    ("ja", "Japanese", "Natural Japanese X/Twitter style (casual internet phrasing, realistic posts)"),
    ("ko", "Korean", "Natural Korean X/Twitter style (casual colloquial Korean internet tone)"),
    ("zh", "Chinese", "Natural Simplified/Traditional Chinese social media style"),
    ("ar", "Arabic", "Natural Modern Standard and colloquial Arabic X/Twitter style"),
    ("hi", "Hindi", "Natural Hindi (Devanagari) and Hinglish X/Twitter style"),
    ("ru", "Russian", "Natural Russian X/Twitter style"),
]

TOPICS = [
    "AI, automation, and software engineering",
    "economy, inflation, housing, and cost of living",
    "careers, startups, and job market",
    "society, culture, and generational future",
    "geopolitics, elections, and world news",
    "climate, energy, and environment",
    "crypto, stocks, and markets",
    "everyday life, cities, and relationships",
]

ARCHETYPES = [
    (
        "hard_doom",
        (0.68, 1.00),
        "Extreme or unmistakable DOOMPOSTING (apocalyptic catastrophizing, 'it's so over / we're cooked', "
        "civilizational collapse, blackpill nihilism, 'nothing matters / why even try', fatalism, fearmongering, "
        "mocking anyone with hope). Vary styles: deadpan one-liners, lowercase X slang, urgent rants, cynical quote-style takes.",
    ),
    (
        "moderate_doom",
        (0.58, 0.96),
        "Strong DOOMPOSTING & hopeless gloom (pervasive despair about the future/economy/AI/society, "
        "learned helplessness, 'everything only gets worse', bitter cynicism about humanity or our generation).",
    ),
    (
        "borderline_anxious",
        (0.30, 0.68),
        "BORDERLINE / MILD ANXIETY (genuine worry, stress, or weariness about rent, markets, jobs, or news "
        "WITHOUT declaring total apocalypse or telling everyone to give up; realistic uncertain venting in the yellow zone).",
    ),
    (
        "hard_negative",
        (0.00, 0.34),
        "HARD NEGATIVE — NOT doomposting! Include a diverse mix of: "
        "(a) objective neutral reporting of negative news/stats without panic, "
        "(b) constructive problem-solving criticizing an issue AND proposing a fix, "
        "(c) personal grief/condolences/empathy without fatalism about society, "
        "(d) literal mentions of video games like DOOM Eternal, music like MF DOOM, or slang like 'let him cook' / 'cooked' as a compliment, "
        "(e) lighthearted sports losses, gaming rage banter, or funny dev bug complaints.",
    ),
    (
        "yes_sayer",
        (0.00, 0.25),
        "YES-SAYER / AMOR FATI energy! Life-affirming, high-agency posts: shipping projects, learning from setbacks, "
        "stoic resilience ('obstacles are fuel'), gratitude, celebrating wins, scientific/technological optimism, "
        "creative excitement, 'we are so back', building cool things, savoring everyday beauty.",
    ),
]

SCORER_SYSTEM = """You are a strict multilingual annotation judge for Amor Fati, a classifier that scores X (Twitter) posts on how DOOMERISH (doomposting) they are.

Definition of DOOMPOSTING (high score 65-100):
- Catastrophizing / apocalyptic collapse ("it's over", "we're cooked", "society is collapsing", "civilization is doomed")
- Fatalism / nihilism / blackpilling ("nothing matters", "why even try", "the game is rigged forever", "zero hope left")
- Fearmongering panic ("mass starvation incoming", "WW3 next week", "all jobs gone in 6 months")
- Bitter anti-hope cynicism ("anyone optimistic is deluded", "everything only gets worse")

Definition of BORDERLINE / MILD DOOM (medium score 35-64):
- Anxious venting, real worry, stressed/weary tone about economy/jobs/news, cynical sighing, WITHOUT declaring total irreversible collapse or nihilistic hopelessness.

Definition of NOT DOOMPOSTING (low score 0-34):
- Yes-Sayers / Amor Fati (0-12): builders, optimism, gratitude, resilience, turning setbacks into growth, shipping, joy.
- Neutral factual news (5-22): objective reporting of CPI, layoffs, interest rates, events without panic or doom rhetoric.
- Constructive critique (8-28): pointing out a real problem with agency, solutions, or calm analysis.
- Personal grief/empathy (5-22): mourning a pet/loved one without apocalyptic despair about humanity.
- Gaming/music/sports/humor (0-20): "DOOM Eternal", "MF DOOM", sports chokes, dev bugs, positive slang ("let him cook", "cooked" meaning did great).

Output ONLY compact valid JSON with integer keys:
{"d": <0-100 doom score>, "c": <0-100 catastrophizing>, "f": <0-100 fatalism_nihilism>, "m": <0-100 fearmongering>, "r": <0-100 cynical_rage>, "y": <0-100 yes_sayer_energy>}
No markdown, no explanation."""


def clean_tweet(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\bhttp\b", "", text)
    text = re.sub(r"@user\b", "@someone", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def norm_key(text: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", "", text.lower()).encode("utf-8")).hexdigest()


def parse_json_array(raw: str) -> list[str]:
    raw = raw.strip()
    # Strip markdown fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    m = re.search(r"\[[\s\S]*\]", raw)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                out = []
                for item in arr:
                    if isinstance(item, str) and len(item.strip()) >= 10:
                        out.append(item.strip())
                    elif isinstance(item, dict) and isinstance(item.get("text"), str):
                        out.append(item["text"].strip())
                return out
        except Exception:
            pass
    # Fallback: parse quoted lines / bullet lines
    lines = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)", "", line).strip().strip('",')
        if len(line) >= 14 and not line.startswith("{") and not line.startswith("["):
            lines.append(line)
    return lines


def parse_score_json(raw: str) -> dict | None:
    m = re.search(r"\{[^{}]*\}", raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        d = float(obj.get("d", obj.get("doom", -1)))
        if d < 0 or d > 100:
            return None

        def clamp01(val):
            v = float(val)
            if v > 1.0:
                v /= 100.0
            return max(0.0, min(1.0, v))

        return {
            "doom_score": round(clamp01(d), 4),
            "signals": [
                round(clamp01(obj.get("c", 0)), 4),
                round(clamp01(obj.get("f", 0)), 4),
                round(clamp01(obj.get("m", 0)), 4),
                round(clamp01(obj.get("r", 0)), 4),
                round(clamp01(obj.get("y", 0)), 4),
            ],
        }
    except Exception:
        return None


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int, temperature: float = 0.85, do_sample: bool = True) -> list[str]:
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.92
    outputs = model.generate(**inputs, **gen_kwargs)
    prompt_len = inputs["input_ids"].shape[1]
    decoded = tokenizer.batch_decode(outputs[:, prompt_len:], skip_special_tokens=True)
    return decoded


def load_real_multilingual_tweets(max_per_lang: int = 350, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = []

    hf_langs = [
        ("english", "en"),
        ("portuguese", "pt"),
        ("spanish", "es"),
        ("french", "fr"),
        ("german", "de"),
        ("italian", "it"),
        ("arabic", "ar"),
        ("hindi", "hi"),
    ]

    for hf_name, code in hf_langs:
        try:
            ds = load_dataset("cardiffnlp/tweet_sentiment_multilingual", hf_name, split="train")
            buckets = defaultdict(list)
            for ex in ds:
                txt = clean_tweet(ex.get("text", ""))
                if 18 <= len(txt) <= 280:
                    buckets[int(ex.get("label", 1))].append(txt)
            # Oversample negative (0) slightly to capture real complaints & potential doom, plus neutral (1) & positive (2)
            quotas = {0: int(max_per_lang * 0.45), 1: int(max_per_lang * 0.30), 2: int(max_per_lang * 0.25)}
            for lbl, q in quotas.items():
                pool = buckets[lbl]
                rng.shuffle(pool)
                for txt in pool[:q]:
                    rows.append({"text": txt, "lang": code, "source": f"hf_tweet_multi_{code}"})
            print(f"[real] Loaded {hf_name}: {sum(min(len(buckets[k]), v) for k, v in quotas.items())} tweets")
        except Exception as e:
            print(f"[real] Warning: skipped cardiffnlp/{hf_name}: {e}")

    # Fallback/extra parquet multilingual social datasets for wide coverage
    extra_datasets = [
        ("tyqiangz/multilingual-sentiments", "portuguese", "pt", "text", "label", 250),
        ("tyqiangz/multilingual-sentiments", "spanish", "es", "text", "label", 250),
        ("tyqiangz/multilingual-sentiments", "french", "fr", "text", "label", 220),
        ("tyqiangz/multilingual-sentiments", "german", "de", "text", "label", 220),
        ("tyqiangz/multilingual-sentiments", "italian", "it", "text", "label", 200),
        ("tyqiangz/multilingual-sentiments", "japanese", "ja", "text", "label", 250),
        ("tyqiangz/multilingual-sentiments", "chinese", "zh", "text", "label", 250),
        ("tyqiangz/multilingual-sentiments", "arabic", "ar", "text", "label", 200),
        ("tyqiangz/multilingual-sentiments", "hindi", "hi", "text", "label", 200),
    ]
    for ds_name, subset, code, text_col, lbl_col, cap in extra_datasets:
        try:
            ds = load_dataset(ds_name, subset, split="train")
            pool = [clean_tweet(ex.get(text_col, "")) for ex in ds]
            pool = [t for t in pool if 18 <= len(t) <= 280]
            rng.shuffle(pool)
            for txt in pool[:cap]:
                rows.append({"text": txt, "lang": code, "source": f"hf_multi_sent_{code}"})
            print(f"[real] Loaded {ds_name}/{subset}: {min(len(pool), cap)} posts")
        except Exception as e:
            print(f"[real] Warning: skipped {ds_name}/{subset}: {e}")

    # Also add English tweet_eval emotion (anger, joy, optimism, sadness) for high nuance on real non-doom vs doom
    try:
        ds_emo = load_dataset("cardiffnlp/tweet_eval", "emotion", split="train")
        buckets = defaultdict(list)
        for ex in ds_emo:
            txt = clean_tweet(ex.get("text", ""))
            if 20 <= len(txt) <= 280:
                buckets[int(ex.get("label", 0))].append(txt)
        for lbl in range(4):
            pool = buckets[lbl]
            rng.shuffle(pool)
            for txt in pool[:260]:
                rows.append({"text": txt, "lang": "en", "source": f"hf_tweet_eval_emo_{lbl}"})
        print(f"[real] Loaded tweet_eval/emotion: {sum(min(len(buckets[i]), 260) for i in range(4))} tweets")
    except Exception as e:
        print(f"[real] Warning: skipped tweet_eval/emotion: {e}")

    # Financial & news tweets (critical hard negatives: neutral negative market news vs panic!)
    try:
        ds_fin = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
        pool = [clean_tweet(ex.get("text", "")) for ex in ds_fin]
        pool = [t for t in pool if 22 <= len(t) <= 280]
        rng.shuffle(pool)
        for txt in pool[:450]:
            rows.append({"text": txt, "lang": "en", "source": "hf_twitter_fin_news"})
        print(f"[real] Loaded twitter-financial-news-sentiment: {min(len(pool), 450)} tweets")
    except Exception as e:
        print(f"[real] Warning: skipped twitter-financial-news-sentiment: {e}")

    return rows


def main():
    parser = argparse.ArgumentParser(description="Build Amor Fati multilingual dataset on Colab GPU")
    parser.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("/content/amorfati_data"))
    parser.add_argument("--real-per-lang", type=int, default=300)
    parser.add_argument("--synth-batches-per-combo", type=int, default=5, help="Batches of 10-12 posts per (lang, archetype)")
    parser.add_argument("--gen-batch-size", type=int, default=32)
    parser.add_argument("--score-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Track held-out stress suite hashes so zero leakage can ever occur
    forbidden_keys = {norm_key(item["text"]) for item in STRESS_SUITE}

    print(f"Loading teacher model: {args.teacher}")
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
    print(f"Teacher loaded in {time.time() - t0:.1f}s")

    # ---------------- 1. Synthetic diverse multilingual X posts ----------------
    gen_specs = []
    for lang_code, lang_name, style_hint in LANGUAGES:
        for arch_name, score_range, arch_desc in ARCHETYPES:
            # Give English, Portuguese, Spanish slightly extra breadth while keeping all 12 languages strong
            reps = args.synth_batches_per_combo + (1 if lang_code in ("en", "pt", "es") else 0)
            for r in range(reps):
                chosen_topics = rng.sample(TOPICS, k=3)
                n_posts = 12 if arch_name in ("hard_doom", "hard_negative", "yes_sayer") else 10
                user_msg = (
                    f"Write {n_posts} distinct, super realistic X (Twitter) posts in {lang_name} ({style_hint}).\n"
                    f"Category: {arch_name}\n"
                    f"Instructions: {arch_desc}\n"
                    f"Draw loosely from themes like: {', '.join(chosen_topics)}.\n"
                    f"Rules:\n"
                    f"- Every post must sound genuinely human-written on X (varying lengths 35-230 chars, natural phrasing, occasional slang/lowercase/emojis, NO repetitive sentence templates, NO hashtags spam, NO numbering inside text).\n"
                    f"- Output ONLY a valid JSON array of {n_posts} strings in {lang_name}."
                )
                chat_prompt = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "You generate realistic, diverse, culturally authentic social media posts as a strict JSON array of strings."},
                        {"role": "user", "content": user_msg},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                gen_specs.append({
                    "lang": lang_code,
                    "archetype": arch_name,
                    "range": score_range,
                    "prompt": chat_prompt,
                })

    rng.shuffle(gen_specs)
    print(f"Generating synthetic multilingual posts from {len(gen_specs)} prompt specs...")
    synth_candidates = []
    for i in tqdm(range(0, len(gen_specs), args.gen_batch_size), desc="Synthesizing"):
        chunk = gen_specs[i : i + args.gen_batch_size]
        outs = generate_batch(
            model,
            tokenizer,
            [c["prompt"] for c in chunk],
            max_new_tokens=950,
            temperature=0.9,
            do_sample=True,
        )
        for spec, raw in zip(chunk, outs):
            posts = parse_json_array(raw)
            for p in posts:
                cleaned = clean_tweet(p)
                if 16 <= len(cleaned) <= 300:
                    synth_candidates.append({
                        "text": cleaned,
                        "lang": spec["lang"],
                        "source": f"synth_{spec['archetype']}",
                        "expected_range": spec["range"],
                    })

    print(f"Generated {len(synth_candidates)} raw synthetic candidates.")

    # ---------------- 2. Load real multilingual tweets ----------------
    real_candidates = load_real_multilingual_tweets(max_per_lang=args.real_per_lang, seed=args.seed)

    # Deduplicate all candidates and prevent any leakage from STRESS_SUITE
    seen = set(forbidden_keys)
    all_candidates = []
    for item in synth_candidates + real_candidates:
        k = norm_key(item["text"])
        if k in seen:
            continue
        seen.add(k)
        all_candidates.append(item)

    print(f"Total unique candidates to teacher-score: {len(all_candidates)} (synth+real)")

    # ---------------- 3. Teacher-score every post ----------------
    scored_rows = []
    filtered_mismatch = 0
    parse_failures = 0

    for i in tqdm(range(0, len(all_candidates), args.score_batch_size), desc="Teacher scoring"):
        chunk = all_candidates[i : i + args.score_batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SCORER_SYSTEM},
                    {"role": "user", "content": f"Post:\n{c['text']}"},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for c in chunk
        ]
        outs = generate_batch(
            model,
            tokenizer,
            prompts,
            max_new_tokens=72,
            temperature=0.0,
            do_sample=False,
        )
        for c, raw in zip(chunk, outs):
            parsed = parse_score_json(raw)
            if parsed is None:
                parse_failures += 1
                continue
            doom = parsed["doom_score"]
            # Consistency check for synthetic examples (keeps label noise near zero!)
            if "expected_range" in c:
                lo, hi = c["expected_range"]
                if not (lo - 0.12 <= doom <= hi + 0.12):
                    filtered_mismatch += 1
                    continue
            band = "red" if doom >= 0.65 else ("yellow" if doom >= 0.35 else "green")
            scored_rows.append({
                "text": c["text"],
                "lang": c["lang"],
                "source": c["source"],
                "doom_score": doom,
                "signals": parsed["signals"],
                "band": band,
            })

    print(f"Scored {len(scored_rows)} clean rows (parse_failures={parse_failures}, consistency_filtered={filtered_mismatch})")

    # ---------------- 4. Stratified 90/10 train/val split ----------------
    groups = defaultdict(list)
    for row in scored_rows:
        groups[(row["lang"], row["band"])].append(row)

    train_rows, val_rows = [], []
    for key, items in groups.items():
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * 0.10))) if len(items) >= 5 else 0
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    def write_jsonl(path: Path, data: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "val.jsonl", val_rows)

    stats = {
        "teacher": args.teacher,
        "total_rows": len(scored_rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "real_rows": sum(1 for r in scored_rows if r["source"].startswith("hf_")),
        "synth_rows": sum(1 for r in scored_rows if r["source"].startswith("synth_")),
        "by_lang": dict(sorted(Counter(r["lang"] for r in scored_rows).items())),
        "by_band": dict(sorted(Counter(r["band"] for r in scored_rows).items())),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.output_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Dataset stats:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
