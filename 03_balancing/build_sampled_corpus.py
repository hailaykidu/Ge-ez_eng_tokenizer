"""
build_sampled_corpus.py

Combines cleaned per-language corpus files (../02_cleaning/corpus_clean/) into
one temperature-sampled training file for spm_train, using exponential
sampling p_l ∝ n_l^alpha so low-resource languages (tigre, geez) get
proportionally upsampled instead of being drowned out by Amharic/Tigrinya/
English volume. alpha closer to 0 flattens the distribution (more upsampling
of small languages); alpha=1 would just reproduce raw proportions.

USAGE
    python build_sampled_corpus.py --indir ../02_cleaning/corpus_clean --outdir .
"""

import argparse
import random
from pathlib import Path


def build_sampled_corpus(indir, outdir, out_name="combined_sampled.txt",
                          alpha=0.3, target_lines_per_lang=None):
    lang_files = {p.stem: p for p in Path(indir).glob("*.txt")
                  if not p.stem.endswith("_flagged")}
    lang_lines = {}
    for lang, path in lang_files.items():
        with open(path, encoding="utf-8") as f:
            lang_lines[lang] = [l.rstrip("\n") for l in f if l.strip()]

    if not lang_lines:
        print("No per-language files found to combine.")
        return

    counts = {l: len(v) for l, v in lang_lines.items()}
    weights = {l: c ** alpha for l, c in counts.items()}
    total_weight = sum(weights.values())
    total_target = target_lines_per_lang or max(counts.values())

    out_file = Path(outdir) / out_name
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sampled_counts = {}
    with open(out_file, "w", encoding="utf-8") as out:
        for lang, lines in lang_lines.items():
            share = weights[lang] / total_weight
            n_needed = int(total_target * share)
            sample = (random.choices(lines, k=n_needed) if n_needed > len(lines)
                      else random.sample(lines, n_needed))
            sampled_counts[lang] = len(sample)
            for line in sample:
                out.write(line + "\n")
            print(f"[combine] {lang}: {counts[lang]} available -> {len(sample)} sampled")

    print(f"\nCombined training file written to: {out_file}")
    print("Next step: bash ../04_validation/train_tokenizer.sh")
    return counts, sampled_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indir", default="../02_cleaning/corpus_clean")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--target-lines-per-lang", type=int, default=None)
    args = parser.parse_args()

    build_sampled_corpus(args.indir, args.outdir, alpha=args.alpha,
                          target_lines_per_lang=args.target_lines_per_lang)


if __name__ == "__main__":
    main()
