/**
 * Lightweight normalization for X/Twitter post text prior to tokenization.
 * Strips noisy URLs while keeping multilingual text, punctuation, slang, and emojis intact.
 */
export function normalizeTweetText(rawText = "") {
  let text = String(rawText ?? "").trim();
  if (!text) return "";
  text = text.replace(/https?:\/\/\S+/gi, "");
  text = text.replace(/\bt\.co\/\S+/gi, "");
  text = text.replace(/\s+/g, " ").trim();
  return text;
}

/**
 * Fast non-cryptographic hash for in-memory tweet caching.
 */
export function hashTweetText(text = "") {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(36);
}
