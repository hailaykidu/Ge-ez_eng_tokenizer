"""
validate_tokenizer.py

Per-language quality check for the trained shared tokenizer: subword
fertility (tokens/word), UNK rate, compression ratio (chars/token), and
round-trip reconstruction. Also spot-checks the morphologically complex
example words from the MoVoC paper (Teklehaymanot et al.) that BPE is known
to fragment badly, as a qualitative sanity check specific to this project.

USAGE
    python validate_tokenizer.py --model geez_en_shared.model \
        --corpus-dir ../02_cleaning/corpus_clean
"""

import argparse
import json
import random
from pathlib import Path

import sentencepiece as spm

# From Table 1 / Section 7 of the MoVoC paper: words standard BPE is known to
# fragment across a morpheme boundary in a way that distorts meaning.
KNOWN_HARD_WORDS = {
    "amharic": ["አልሰበሩም", "የማይሰብረው", "መምህርነት"],
    "tigrinya": ["ኣይትከውንን", "ምሕዳራት"],
}


def evaluate_file(sp, path: Path, sample_size=2000, seed=13):
    with open(path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    if not lines:
        return None

    random.seed(seed)
    sample = random.sample(lines, min(sample_size, len(lines)))

    total_tokens = total_words = total_chars = unk_tokens = 0
    roundtrip_failures = 0
    unk_id = sp.unk_id()

    for line in sample:
        ids = sp.encode(line, out_type=int)
        total_tokens += len(ids)
        total_words += max(len(line.split()), 1)
        total_chars += len(line)
        unk_tokens += sum(1 for i in ids if i == unk_id)
        if sp.decode(ids) != line:
            roundtrip_failures += 1

    return {
        "lines_sampled": len(sample),
        "fertility_tokens_per_word": round(total_tokens / total_words, 3),
        "compression_chars_per_token": round(total_chars / total_tokens, 3),
        "unk_rate": round(unk_tokens / total_tokens, 5),
        "roundtrip_failure_rate": round(roundtrip_failures / len(sample), 5),
    }


def check_hard_words(sp):
    results = {}
    for lang, words in KNOWN_HARD_WORDS.items():
        results[lang] = []
        for word in words:
            pieces = sp.encode(word, out_type=str)
            roundtrip_ok = sp.decode(sp.encode(word, out_type=int)) == word
            results[lang].append({
                "word": word,
                "pieces": pieces,
                "n_pieces": len(pieces),
                "roundtrip_ok": roundtrip_ok,
            })
    return results


def check_bilin_byte_fallback(sp):
    """Bilin (byn) has zero collected corpus (see SOURCES.md) — the only way
    the tokenizer can represent it at all is via byte_fallback. This can't
    validate against real Bilin text (none was found anywhere), so it only
    confirms byte_fallback is actually active and lossless for arbitrary
    Ethiopic-script input the model never trained on."""
    probe = "ብሊን ቋንቋ"  # "Bilin language" written in Ge'ez script, per Wikipedia
    ids = sp.encode(probe, out_type=int)
    return {
        "probe": probe,
        "n_pieces": len(ids),
        "roundtrip_ok": sp.decode(ids) == probe,
        "note": "No Bilin corpus exists to train on (see SOURCES.md) — this "
                "only confirms byte_fallback keeps unseen Ge'ez-script text "
                "lossless, not that Bilin gets meaningful subword coverage.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus-dir", default="../02_cleaning/corpus_clean")
    parser.add_argument("--report", default="./report.md")
    args = parser.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.model)

    per_lang = {}
    for path in sorted(Path(args.corpus_dir).glob("*.txt")):
        if path.stem.endswith("_flagged"):
            continue
        result = evaluate_file(sp, path)
        if result:
            per_lang[path.stem] = result
            print(f"{path.stem}: {result}")

    hard_words = check_hard_words(sp)
    bilin_check = check_bilin_byte_fallback(sp)

    with open(args.report, "w", encoding="utf-8") as f:
        f.write("# Tokenizer Validation Report\n\n")
        f.write(f"Model: `{args.model}`, vocab size: {sp.vocab_size()}\n\n")
        f.write("## Per-language metrics (sampled)\n\n")
        f.write("| Language | Lines sampled | Fertility (tok/word) | "
                 "Compression (chars/tok) | UNK rate | Roundtrip failure rate |\n")
        f.write("|---|---|---|---|---|---|\n")
        for lang, r in per_lang.items():
            f.write(f"| {lang} | {r['lines_sampled']} | "
                    f"{r['fertility_tokens_per_word']} | "
                    f"{r['compression_chars_per_token']} | {r['unk_rate']} | "
                    f"{r['roundtrip_failure_rate']} |\n")

        f.write("\n## Morphologically hard words (from the MoVoC paper)\n\n")
        for lang, words in hard_words.items():
            f.write(f"\n**{lang}**\n\n")
            for w in words:
                f.write(f"- `{w['word']}` -> {w['pieces']} "
                        f"({w['n_pieces']} pieces, roundtrip "
                        f"{'OK' if w['roundtrip_ok'] else 'FAILED'})\n")

        f.write("\n## Bilin (byn) byte-fallback check\n\n")
        f.write(f"- probe: `{bilin_check['probe']}` -> {bilin_check['n_pieces']} "
                f"pieces, roundtrip {'OK' if bilin_check['roundtrip_ok'] else 'FAILED'}\n")
        f.write(f"- {bilin_check['note']}\n")

    print(f"\nReport written to {args.report}")


if __name__ == "__main__":
    main()
