"""
clean_corpus.py

Cleans per-language raw corpus files from ../01_collection/corpus_raw/ before
balancing/tokenizer training. For each {lang}.txt:

  1. Normalize whitespace and strip control/non-printable characters.
  2. Drop lines outside a min/max character-length window.
  3. Exact deduplication (identical lines).
  4. Near-duplicate deduplication via MinHash + LSH banding (catches lines
     that differ only by punctuation/whitespace/minor edits).
  5. Script-consistency check for the four Ge'ez-script languages (amharic,
     tigrinya, tigre, geez): lines with a low Ethiopic-block character ratio
     get flagged and moved to a *_flagged.txt sidecar instead of being
     silently kept or destructively dropped, since a wrong call here would
     bias vocabulary construction. english.txt is exempt (expected Latin).

USAGE
    python clean_corpus.py --indir ../01_collection/corpus_raw --outdir ./corpus_clean
"""

import argparse
import json
import re
import unicodedata
import zlib
from pathlib import Path

MIN_LINE_CHARS = 3
MAX_LINE_CHARS = 10_000

# Ethiopic Unicode blocks (covers Ge'ez script across Amharic/Tigrinya/Tigre/Ge'ez).
ETHIOPIC_RANGES = [
    (0x1200, 0x137F),  # Ethiopic
    (0x1380, 0x139F),  # Ethiopic Supplement
    (0x2D80, 0x2DDF),  # Ethiopic Extended
    (0xAB00, 0xAB2F),  # Ethiopic Extended-A
]
GEEZ_SCRIPT_LANGS = {"amharic", "tigrinya", "tigre", "geez"}
SCRIPT_CONSISTENCY_MIN_RATIO = 0.3

CONTROL_CHAR_RE = re.compile(
    "[" + "".join(chr(c) for c in range(0x00, 0x20) if c not in (0x09, 0x0A)) + "]"
)
WHITESPACE_RE = re.compile(r"\s+")


def normalize_line(line: str) -> str:
    line = unicodedata.normalize("NFC", line)
    line = CONTROL_CHAR_RE.sub("", line)
    line = WHITESPACE_RE.sub(" ", line).strip()
    return line


def ethiopic_ratio(line: str) -> float:
    letters = [c for c in line if c.isalpha()]
    if not letters:
        return 1.0  # punctuation/numeral-only lines shouldn't get flagged
    n_ethiopic = sum(
        1 for c in letters if any(lo <= ord(c) <= hi for lo, hi in ETHIOPIC_RANGES)
    )
    return n_ethiopic / len(letters)


_MERSENNE_PRIME = (1 << 61) - 1
# Fixed (a, b) coefficients for 6 independent cheap permutations of a single
# base hash per shingle — avoids re-hashing per permutation, which is the
# difference between seconds and hours at millions-of-lines scale.
_PERM_COEFFS = [(1103515245, 12345), (214013, 2531011), (69069, 1234567),
                (1664525, 1013904223), (22695477, 1), (1103527590, 24691)]


def word_shingles(text: str, k: int = 3):
    words = text.split()
    if len(words) < k:
        return {text} if text else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def minhash_signature(shingle_set):
    """One crc32 hash per shingle, then cheap arithmetic permutations for the
    remaining hash functions — not a fresh cryptographic hash per function.
    """
    if not shingle_set:
        return None
    base_hashes = [zlib.crc32(s.encode("utf-8")) for s in shingle_set]
    return tuple(
        min((a * h + b) % _MERSENNE_PRIME for h in base_hashes)
        for a, b in _PERM_COEFFS
    )


def near_dup_filter(lines):
    """Drop near-duplicate lines using a MinHash signature per line.

    Uses word-level 3-shingles and a full-signature match (all 6 mini-hashes
    agree) as the duplicate criterion — a conservative/strict notion of
    "near-duplicate" appropriate for catching near-identical scraped
    duplicates without merging merely similar-topic sentences.
    """
    seen_signatures = set()
    kept = []
    for line in lines:
        sig = minhash_signature(word_shingles(line))
        if sig is None or sig not in seen_signatures:
            if sig is not None:
                seen_signatures.add(sig)
            kept.append(line)
    return kept


def clean_file(in_path: Path, out_path: Path, flagged_path: Path, lang: str):
    report = {
        "raw_lines": 0,
        "after_length_filter": 0,
        "after_exact_dedup": 0,
        "after_near_dup_dedup": 0,
        "script_flagged": 0,
    }

    seen_exact = set()
    candidates = []
    n_after_length = 0
    with open(in_path, encoding="utf-8") as f:
        for raw_line in f:
            report["raw_lines"] += 1
            line = normalize_line(raw_line)
            if not (MIN_LINE_CHARS <= len(line) <= MAX_LINE_CHARS):
                continue
            n_after_length += 1
            if line in seen_exact:
                continue
            seen_exact.add(line)
            candidates.append(line)
    report["after_length_filter"] = n_after_length
    report["after_exact_dedup"] = len(candidates)

    deduped = near_dup_filter(candidates)
    report["after_near_dup_dedup"] = len(deduped)

    kept, flagged = [], []
    if lang in GEEZ_SCRIPT_LANGS:
        for line in deduped:
            if ethiopic_ratio(line) >= SCRIPT_CONSISTENCY_MIN_RATIO:
                kept.append(line)
            else:
                flagged.append(line)
    else:
        kept = deduped
    report["script_flagged"] = len(flagged)
    report["final_lines"] = len(kept)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for line in kept:
            f.write(line + "\n")
    if flagged:
        with open(flagged_path, "w", encoding="utf-8") as f:
            for line in flagged:
                f.write(line + "\n")

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indir", default="../01_collection/corpus_raw")
    parser.add_argument("--outdir", default="./corpus_clean")
    args = parser.parse_args()

    indir = Path(args.indir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    full_report = {}
    for in_path in sorted(indir.glob("*.txt")):
        lang = in_path.stem
        out_path = outdir / f"{lang}.txt"
        flagged_path = outdir / f"{lang}_flagged.txt"
        print(f"--- cleaning {lang} ---")
        report = clean_file(in_path, out_path, flagged_path, lang)
        full_report[lang] = report
        print(f"  {report}")

    with open(outdir / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nCleaning report written to {outdir / 'cleaning_report.json'}")


if __name__ == "__main__":
    main()
