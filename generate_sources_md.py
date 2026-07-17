"""
generate_sources_md.py

Renders 01_collection/corpus_raw/manifest.json into a human-readable
SOURCES.md: per-language table of source, license, rows, and size.

USAGE
    python generate_sources_md.py
"""

import json
from pathlib import Path

MANIFEST_PATH = Path("01_collection/corpus_raw/manifest.json")
CORPUS_DIR = Path("01_collection/corpus_raw")
OUT_PATH = Path("SOURCES.md")


def human_bytes(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def main():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    lines = ["# Corpus Sources\n",
             "Generated from `01_collection/corpus_raw/manifest.json`. "
             "Every source below was verified directly against the HF "
             "datasets-server API or the GitHub API during collection — "
             "see the plan doc for methodology.\n",
             "Per-language totals are actual on-disk file sizes (ground "
             "truth for the ~8GB target); per-source rows/chars come from "
             "the manifest and are character counts, not bytes — Ge'ez-"
             "script UTF-8 runs ~2-3 bytes/char, so they undercount actual "
             "size and are shown only to compare sources' relative "
             "contribution within a language.\n"]

    grand_total_bytes = 0
    for lang in sorted(manifest.keys()):
        sources = manifest[lang]
        file_path = CORPUS_DIR / f"{lang}.txt"
        lang_bytes = file_path.stat().st_size if file_path.exists() else 0
        grand_total_bytes += lang_bytes
        lines.append(f"\n## {lang.capitalize()} — {human_bytes(lang_bytes)} on disk\n")
        lines.append("| Source | Rows | Chars | License |")
        lines.append("|---|---|---|---|")
        for src, info in sorted(sources.items(), key=lambda x: -x[1]["chars"]):
            lines.append(f"| {src} | {info['rows']:,} | "
                         f"{info['chars']:,} | {info['license']} |")

    lines.append(f"\n## Grand total (on disk): {human_bytes(grand_total_bytes)}\n")

    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({human_bytes(grand_total_bytes)} across "
          f"{len(manifest)} languages)")


if __name__ == "__main__":
    main()
