const textEncoder = new TextEncoder();

/**
 * Compact, dependency-free byte-safe SentencePiece/Unigram-compatible tokenizer.
 * Matches PythonCompactTokenizer in training/scripts/export_onnx.py 1:1,
 * including proper UTF-16 surrogate pair handling for emojis & supplementary CJK.
 */
export class CompactSubwordTokenizer {
  constructor(config) {
    this.vocab = config.vocab || {};
    this.unkId = config.unk_id ?? 0;
    this.clsId = config.cls_id ?? config.bos_id ?? 2;
    this.sepId = config.sep_id ?? config.eos_id ?? 3;
    this.padId = config.pad_id ?? 0;
    this.maxLength = config.max_length ?? 192;
    this.lowercase = Boolean(config.lowercase);
    this.prefixMarker = config.prefix_marker ?? "\u2581";
    this.prefixFirstWord = Boolean(config.prefix_first_word);
    this.byteFallback = config.byte_fallback !== false;
    this.maxTokenChars = config.max_token_chars ?? 24;
  }

  encodePiece(piece) {
    if (Object.prototype.hasOwnProperty.call(this.vocab, piece)) {
      return [this.vocab[piece]];
    }
    const ids = [];
    // Iterate by Unicode code points (matching Python str indexing!)
    const chars = Array.from(piece);
    const n = chars.length;
    let i = 0;

    while (i < n) {
      let matchedId = null;
      let matchedLen = 0;
      const maxEnd = Math.min(n, i + this.maxTokenChars);
      for (let end = maxEnd; end > i; end--) {
        const sub = chars.slice(i, end).join("");
        if (Object.prototype.hasOwnProperty.call(this.vocab, sub)) {
          matchedId = this.vocab[sub];
          matchedLen = end - i;
          break;
        }
      }
      if (matchedId !== null) {
        ids.push(matchedId);
        i += matchedLen;
      } else if (this.byteFallback) {
        const bytes = textEncoder.encode(chars[i]);
        for (const b of bytes) {
          const hex = `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`;
          ids.push(
            Object.prototype.hasOwnProperty.call(this.vocab, hex)
              ? this.vocab[hex]
              : this.unkId
          );
        }
        i += 1;
      } else {
        ids.push(this.unkId);
        i += 1;
      }
    }
    return ids;
  }

  encode(rawText = "", maxLength = this.maxLength) {
    let text = String(rawText ?? "").normalize("NFKC").trim();
    if (this.lowercase) text = text.toLowerCase();
    const words = text ? text.split(/\s+/) : [];
    const tokenIds = [this.clsId];

    for (let idx = 0; idx < words.length; idx++) {
      const usePrefix = this.prefixFirstWord || idx > 0;
      const piece = usePrefix ? `${this.prefixMarker}${words[idx]}` : words[idx];
      const pieceIds = this.encodePiece(piece);
      for (const id of pieceIds) {
        if (tokenIds.length >= maxLength - 1) break;
        tokenIds.push(id);
      }
      if (tokenIds.length >= maxLength - 1) break;
    }

    tokenIds.push(this.sepId);
    const inputIds = new BigInt64Array(tokenIds.length);
    const attentionMask = new BigInt64Array(tokenIds.length);
    for (let i = 0; i < tokenIds.length; i++) {
      inputIds[i] = BigInt(tokenIds[i]);
      attentionMask[i] = 1n;
    }
    return {
      tokenIds,
      inputIds,
      attentionMask,
      length: tokenIds.length,
    };
  }
}
