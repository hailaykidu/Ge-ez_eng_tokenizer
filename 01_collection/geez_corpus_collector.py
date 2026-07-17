"""
geez_corpus_collector.py

Pulls together text data for a shared Ge'ez-script + English SentencePiece
Unigram tokenizer, covering: English (eng), Amharic (amh), Tigrinya (tir),
Tigre (tig), Bilin/Blin (byn), and Classical Ge'ez (gez).

INSTALL
    pip install datasets huggingface_hub

AUTH (required for gated datasets: sil-ai/bloom-lm, some OSCAR releases)
    huggingface-cli login
    # or: export HF_TOKEN=hf_xxx

USAGE
    python geez_corpus_collector.py --outdir ./corpus_raw
    python geez_corpus_collector.py --outdir ./corpus_raw --skip madlad glot500

NOTE ON RELIABILITY
Hugging Face dataset schemas, config names, and gating rules change over
time, and low-resource language codes are sometimes inconsistent between
datasets. Every fetch_* function below is wrapped in try/except and prints
a clear message on failure instead of crashing, so a failed source just
means "check that one manually" rather than losing everything else you
already pulled. Re-run with --skip to avoid re-fetching sources that
already worked.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

try:
    from datasets import load_dataset
except ImportError:
    sys.exit("Missing dependency. Run: pip install datasets huggingface_hub")


# BCP-47 / ISO-639-3 style codes as used by MADLAD-400 and Glot500 respectively.
# These occasionally diverge from the "textbook" ISO code — if a fetch fails,
# check the dataset's own language list on its HF page and adjust here.
MADLAD_CODES = {
    "amharic": ["am"],
    "tigrinya": ["ti"],
    "tigre": ["tig"],
    "bilin": ["byn"],
    "geez": ["gez"],
}

GLOT500_CODES = {
    "amharic": ["amh_Ethi"],
    "tigrinya": ["tir_Ethi"],
    "tigre": ["tig_Ethi"],
    "bilin": ["byn_Ethi"],
    "geez": ["gez_Ethi"],
}

BLOOM_CODE_MAP = {
    "amh": "amharic", "tir": "tigrinya", "tig": "tigre",
    "byn": "bilin", "gez": "geez", "eng": "english",
}

# License per source key, keyed the same way as the `stats` dict entries
# written by each fetch_* function below. Used to build manifest.json /
# SOURCES.md so every collected byte has a traceable license.
SOURCE_LICENSES = {
    "afriberta-corpus": "per HF dataset card (castorini/afriberta-corpus)",
    "amharic-sentiments-corpus": "per HF dataset card (michsethowusu/amharic-sentiments-corpus)",
    "OSCAR-2301": "OSCAR terms of use (gated)",
    "mC4": "ODC-BY",
    "amharic-sentences-corpus": "per HF dataset card (rasyosef/amharic-sentences-corpus)",
    "amharic-pretraining-corpus": "per HF dataset card (yordanoswuletaw/amharic-pretraining-corpus)",
    "GLOCR-news": "per HF dataset card (fgaim/GLOCR-Tigrinya)",
    "GLOCR-bible": "per HF dataset card (fgaim/GLOCR-Tigrinya)",
    "tigrinya-squad(contexts)": "per HF dataset card (fgaim/tigrinya-squad)",
    "TigrinyaLargeText": "per HF dataset card (mewaeltsegay/TigrinyaLargeText)",
    "haddas-tigrinya-corpus": "per HF dataset card (SIMBA9657/haddas-tigrinya-corpus)",
    "tigre-data-lexicon": "CC-BY-SA-4.0 (BeitTigreAI)",
    "tigre-data-monolingual-text": "CC-BY-SA-4.0 (BeitTigreAI)",
    "Eng-Geez": "per HF dataset card (Bedru/Eng-Geez)",
    "MADLAD-400": "ODC-BY",
    "Glot500": "ODC-BY",
    "GlotCC": "CC0-1.0 (cis-lmu/GlotCC-V1)",
    "bloom-lm": "SIL RAIL-M (non-commercial, gated)",
    "finetranslations": "ODC-By (HuggingFaceFW/finetranslations)",
}


def license_for(source_key):
    """Look up a license string for a stats source key like 'Glot500[amh_Ethi]'."""
    base = source_key.split("[")[0]
    return SOURCE_LICENSES.get(base, "unknown — check dataset card")


def write_manifest(outdir, stats):
    """Write manifest.json: per-source rows/chars/license, for SOURCES.md generation."""
    manifest = defaultdict(dict)
    for lang, sources in stats.items():
        for src, (n_rows, n_chars) in sources.items():
            manifest[lang][src] = {
                "rows": n_rows,
                "chars": n_chars,
                "license": license_for(src),
            }
    with open(outdir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def save_lines(path: Path, lines):
    """Append text lines to a per-language raw-text file, return char count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_chars = 0
    with open(path, "a", encoding="utf-8") as f:
        for line in lines:
            line = (line or "").strip()
            if not line:
                continue
            f.write(line + "\n")
            n_chars += len(line)
    return n_chars


def save_lines_capped(path: Path, lines, max_bytes):
    """Like save_lines, but stops once max_bytes have been written.

    Used with streaming=True datasets for sources whose true size isn't
    known ahead of time (e.g. web-crawl-derived corpora), so a single
    source can't balloon past what's proportionate for an ~8GB combined
    target across five languages. Returns (n_rows, n_chars).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    n_chars = 0
    written_bytes = 0
    with open(path, "a", encoding="utf-8") as f:
        for line in lines:
            line = (line or "").strip()
            if not line:
                continue
            b = len(line.encode("utf-8")) + 1
            if written_bytes + b > max_bytes:
                break
            f.write(line + "\n")
            written_bytes += b
            n_chars += len(line)
            n_rows += 1
    return n_rows, n_chars


def report(stats):
    print("\n=== Corpus collection summary ===")
    print(f"{'language':10s} {'source':32s} {'rows':>10s} {'chars':>14s}")
    for lang, sources in stats.items():
        for src, (n_rows, n_chars) in sources.items():
            print(f"{lang:10s} {src:32s} {n_rows:10d} {n_chars:14d}")


# ---------------------------------------------------------------------------
# Per-language / per-dataset fetchers
# ---------------------------------------------------------------------------

def fetch_amharic(outdir, stats):
    lang = "amharic"

    try:
        ds = load_dataset("castorini/afriberta-corpus", "amharic", split="train")
        n = save_lines(outdir / f"{lang}.txt", ds["text"])
        stats[lang]["afriberta-corpus"] = (len(ds), n)
    except Exception as e:
        print(f"[amharic] afriberta-corpus failed: {e}")

    try:
        ds = load_dataset("michsethowusu/amharic-sentiments-corpus", split="train")
        col = "Text" if "Text" in ds.column_names else ds.column_names[0]
        n = save_lines(outdir / f"{lang}.txt", ds[col])
        stats[lang]["amharic-sentiments-corpus"] = (len(ds), n)
    except Exception as e:
        print(f"[amharic] amharic-sentiments-corpus failed: {e}")

    # OSCAR is gated on some releases — needs `huggingface-cli login`.
    try:
        ds = load_dataset("oscar-corpus/OSCAR-2301", "am", split="train",
                           trust_remote_code=True)
        n = save_lines(outdir / f"{lang}.txt", ds["text"])
        stats[lang]["OSCAR-2301"] = (len(ds), n)
    except Exception as e:
        print(f"[amharic] OSCAR-2301 failed (likely needs HF login/terms accepted): {e}")

    # mC4 — repo naming varies by mirror; try the common one and note the fallback.
    try:
        ds = load_dataset("mc4", "am", split="train", trust_remote_code=True)
        n = save_lines(outdir / f"{lang}.txt", ds["text"])
        stats[lang]["mC4"] = (len(ds), n)
    except Exception as e:
        print(f"[amharic] mC4 failed (try config name 'am' on allenai/c4 or "
              f"'legacy/mc4' if this repo id has moved): {e}")

    try:
        ds = load_dataset("rasyosef/amharic-sentences-corpus", split="train")
        n = save_lines(outdir / f"{lang}.txt", ds["text"])
        stats[lang]["amharic-sentences-corpus"] = (len(ds), n)
    except Exception as e:
        print(f"[amharic] amharic-sentences-corpus failed: {e}")

    # This dataset card advertises ~103M rows and turned out to be ~42GB
    # undownloaded — way beyond what's proportionate for an ~8GB combined
    # target, so it's streamed with a hard byte cap instead of fully pulled.
    try:
        ds = load_dataset("yordanoswuletaw/amharic-pretraining-corpus",
                           split="train", streaming=True)
        n_rows, n = save_lines_capped(outdir / f"{lang}.txt",
                                       (row["text"] for row in ds),
                                       max_bytes=1_500_000_000)
        stats[lang]["amharic-pretraining-corpus"] = (n_rows, n)
    except Exception as e:
        print(f"[amharic] amharic-pretraining-corpus failed: {e}")


def fetch_tigrinya(outdir, stats):
    lang = "tigrinya"

    try:
        ds = load_dataset("castorini/afriberta-corpus", "tigrinya", split="train")
        n = save_lines(outdir / f"{lang}.txt", ds["text"])
        stats[lang]["afriberta-corpus"] = (len(ds), n)
    except Exception as e:
        print(f"[tigrinya] afriberta-corpus failed: {e}")

    # GLOCR-Tigrinya: 'news' and 'bible' subsets carry real running text labels.
    for subset in ["news", "bible"]:
        try:
            ds = load_dataset("fgaim/GLOCR-Tigrinya", subset, split="train")
            n = save_lines(outdir / f"{lang}.txt", ds["text"])
            stats[lang][f"GLOCR-{subset}"] = (len(ds), n)
        except Exception as e:
            print(f"[tigrinya] GLOCR-Tigrinya[{subset}] failed: {e}")

    # Tigrinya-SQuAD: pull unique 'context' paragraphs (prose, not Q/A pairs).
    try:
        ds = load_dataset("fgaim/tigrinya-squad", split="train")
        contexts = list({row["context"] for row in ds})
        n = save_lines(outdir / f"{lang}.txt", contexts)
        stats[lang]["tigrinya-squad(contexts)"] = (len(contexts), n)
    except Exception as e:
        print(f"[tigrinya] tigrinya-squad failed: {e}")

    # Size wasn't verified ahead of time (unlike the sources above), so this
    # streams with a defensive cap rather than risking another oversized pull
    # like amharic-pretraining-corpus did.
    try:
        ds = load_dataset("mewaeltsegay/TigrinyaLargeText", split="train", streaming=True)
        n_rows, n = save_lines_capped(outdir / f"{lang}.txt",
                                       (row["content"] for row in ds),
                                       max_bytes=500_000_000)
        stats[lang]["TigrinyaLargeText"] = (n_rows, n)
    except Exception as e:
        print(f"[tigrinya] TigrinyaLargeText failed: {e}")

    try:
        ds = load_dataset("SIMBA9657/haddas-tigrinya-corpus", split="train")
        n = save_lines(outdir / f"{lang}.txt", ds["text"])
        stats[lang]["haddas-tigrinya-corpus"] = (len(ds), n)
    except Exception as e:
        print(f"[tigrinya] haddas-tigrinya-corpus failed: {e}")


def fetch_tigre(outdir, stats):
    try:
        ds = load_dataset("BeitTigreAI/tigre-data-lexicon", split="train")
        col = ds.column_names[0]
        n = save_lines(outdir / "tigre.txt", [str(r) for r in ds[col]])
        stats["tigre"]["tigre-data-lexicon"] = (len(ds), n)
    except Exception as e:
        print(f"[tigre] tigre-data-lexicon failed: {e}")

    # Real running-text corpus (490K rows) — the lexicon above is just word
    # entries, this is actual prose. HF's auto-format-detection fails on this
    # repo (it also ships an arrow_format/ dump alongside data.parquet), so
    # data_files must be pinned explicitly to the parquet file.
    try:
        ds = load_dataset("BeitTigreAI/tigre-data-monolingual-text",
                           data_files="data.parquet", split="train")
        n = save_lines(outdir / "tigre.txt", ds["text"])
        stats["tigre"]["tigre-data-monolingual-text"] = (len(ds), n)
    except Exception as e:
        print(f"[tigre] tigre-data-monolingual-text failed: {e}")


# davidstap/biblenlp-corpus-mmteb was dropped: despite advertising 858+
# languages, its 828 actual eng-XXX configs were checked directly against
# the HF datasets-server API and none of them are gez/tig/byn/tir/amh — it
# cannot contribute to this project regardless of how it's queried.


def fetch_finetranslations(outdir, stats):
    """
    HuggingFaceFW/finetranslations: FineWeb2 web text machine-translated
    to/from English via Gemma3. Configs verified directly against the HF
    datasets-server API: amh_Ethi, tir_Ethi, and tig_Ethi exist (gez_Ethi and
    byn_Ethi do not). 'og_full_text' is the original-language text; the
    paired 'translated_text' is English, so this also seeds the english.txt
    file that otherwise has no source at all.

    CAVEAT on tig_Ethi: automatic language-ID on CommonCrawl-derived corpora
    is known to confuse Tigre with the much more common Tigrinya (shared
    script, many cognates). Treat this as supplementary to the verified
    BeitTigreAI Tigre corpus in fetch_tigre(), not a primary source.
    """
    # FineWeb2-derived, so treat as unbounded like amharic-pretraining-corpus:
    # stream with a per-language byte cap instead of a full download.
    configs = {
        "amh_Ethi": ("amharic", 500_000_000),
        "tir_Ethi": ("tigrinya", 500_000_000),
        "tig_Ethi": ("tigre", 200_000_000),
    }
    for config, (lang, cap) in configs.items():
        try:
            ds = load_dataset("HuggingFaceFW/finetranslations", config,
                               split="train", streaming=True)
            lang_path = outdir / f"{lang}.txt"
            eng_path = outdir / "english.txt"
            lang_path.parent.mkdir(parents=True, exist_ok=True)
            n_rows = n_chars = n_eng_rows = n_eng_chars = 0
            lang_bytes = eng_bytes = 0
            with open(lang_path, "a", encoding="utf-8") as lf, \
                 open(eng_path, "a", encoding="utf-8") as ef:
                for row in ds:
                    if lang_bytes >= cap and eng_bytes >= cap:
                        break
                    og = (row.get("og_full_text") or "").strip()
                    if og and lang_bytes < cap:
                        b = len(og.encode("utf-8")) + 1
                        lf.write(og + "\n")
                        lang_bytes += b
                        n_chars += len(og)
                        n_rows += 1
                    en = (row.get("translated_text") or "").strip()
                    if en and eng_bytes < cap:
                        b = len(en.encode("utf-8")) + 1
                        ef.write(en + "\n")
                        eng_bytes += b
                        n_eng_chars += len(en)
                        n_eng_rows += 1
            stats[lang][f"finetranslations[{config}]"] = (n_rows, n_chars)
            stats["english"][f"finetranslations[{config}]"] = (n_eng_rows, n_eng_chars)
        except Exception as e:
            print(f"[finetranslations] '{config}' ({lang}) failed: {e}")


def fetch_geez(outdir, stats):
    """
    Bedru/Eng-Geez: only 2,107 English-Ge'ez sentence pairs — small, but it's
    the only real Ge'ez text corpus found on HF (gez is absent from every
    broad-coverage multilingual dataset checked: GlotCC, FineTranslations,
    biblenlp-corpus-mmteb).
    """
    try:
        ds = load_dataset("Bedru/Eng-Geez", split="train")
        n = save_lines(outdir / "geez.txt", ds["Geez"])
        stats["geez"]["Eng-Geez"] = (len(ds), n)
        n_eng = save_lines(outdir / "english.txt", ds["English"])
        stats["english"]["Eng-Geez"] = (len(ds), n_eng)
    except Exception as e:
        print(f"[geez] Eng-Geez failed: {e}")


GLOTCC_CODES = {
    "amharic": ("amh-Ethi", 500_000_000),
    "tigrinya": ("tir-Ethi", 500_000_000),
    "tigre": ("tig-Ethi", 200_000_000),
}


def fetch_glotcc(outdir, stats):
    """
    cis-lmu/GlotCC-V1: CC0-1.0, CommonCrawl-derived, 1,255 language-script
    configs verified directly against the HF datasets-server API. amh-Ethi,
    tir-Ethi, tig-Ethi exist; gez-Ethi and byn-Ethi do not. Streamed with a
    byte cap per language for the same reason as finetranslations above.

    Same CAVEAT as finetranslations on tig-Ethi: CommonCrawl language-ID
    conflates Tigre with Tigrinya, so treat as supplementary to the verified
    BeitTigreAI Tigre corpus, not a primary source.
    """
    # GlotCC ships its own per-row language-ID confidence (identification-prob);
    # filtering on it directly mitigates the Tigre/Tigrinya LID-confusion risk
    # instead of just flagging it after the fact.
    MIN_LID_PROB = 0.5
    for lang, (config, cap) in GLOTCC_CODES.items():
        try:
            ds = load_dataset("cis-lmu/GlotCC-V1", config, split="train", streaming=True)
            confident_rows = (row["content"] for row in ds
                               if row.get("identification-prob", 1.0) >= MIN_LID_PROB)
            n_rows, n = save_lines_capped(outdir / f"{lang}.txt", confident_rows, max_bytes=cap)
            stats[lang][f"GlotCC[{config}]"] = (n_rows, n)
        except Exception as e:
            print(f"[GlotCC] '{config}' ({lang}) failed: {e}")


def fetch_madlad400(outdir, stats):
    for lang, codes in MADLAD_CODES.items():
        for code in codes:
            try:
                ds = load_dataset("allenai/madlad-400", code, split="clean",
                                   trust_remote_code=True)
                n = save_lines(outdir / f"{lang}.txt", ds["text"])
                stats[lang][f"MADLAD-400[{code}]"] = (len(ds), n)
            except Exception as e:
                print(f"[madlad-400] '{code}' ({lang}) unavailable or failed: {e}")


def fetch_glot500(outdir, stats):
    for lang, codes in GLOT500_CODES.items():
        for code in codes:
            try:
                ds = load_dataset("cis-lmu/Glot500", code, split="train",
                                   trust_remote_code=True)
                n = save_lines(outdir / f"{lang}.txt", ds["text"])
                stats[lang][f"Glot500[{code}]"] = (len(ds), n)
            except Exception as e:
                print(f"[Glot500] '{code}' ({lang}) unavailable or failed: {e}")


def fetch_bloom_library(outdir, stats):
    """
    sil-ai/bloom-lm — 363 languages, religious/children's-book text.
    GATED: accept terms on the dataset's HF page, then `huggingface-cli login`.
    License: SIL RAIL-M, non-commercial. Fine for tokenizer/research use,
    but don't fold this text into anything commercial (e.g. your storefront).
    """
    for code, lang in BLOOM_CODE_MAP.items():
        try:
            ds = load_dataset("sil-ai/bloom-lm", code, split="train")
            n = save_lines(outdir / f"{lang}.txt", ds["text"])
            stats[lang][f"bloom-lm[{code}]"] = (len(ds), n)
        except Exception as e:
            print(f"[bloom-lm] '{code}' ({lang}) failed (check gated access "
                  f"and that this language code exists in the release): {e}")


# ---------------------------------------------------------------------------
# Balancing (temperature-sampled combination) lives in
# 03_balancing/build_sampled_corpus.py — it runs on cleaned output from
# 02_cleaning/, not directly on this script's raw output.
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="./corpus_raw")
    parser.add_argument("--skip", nargs="*", default=[],
                         help="groups to skip, e.g. --skip madlad glot500 bloom")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(dict)

    steps = [
        ("amharic", fetch_amharic),
        ("tigrinya", fetch_tigrinya),
        ("tigre", fetch_tigre),
        ("geez", fetch_geez),
        ("finetranslations", fetch_finetranslations),
        ("glotcc", fetch_glotcc),
        ("madlad", fetch_madlad400),
        ("glot500", fetch_glot500),
        ("bloom", fetch_bloom_library),
    ]

    for name, fn in steps:
        if name in args.skip:
            print(f"--- skipping {name} ---")
            continue
        print(f"\n--- running {name} ---")
        fn(outdir, stats)

    report(stats)
    with open(outdir / "collection_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"\nStats written to {outdir / 'collection_stats.json'}")

    write_manifest(outdir, stats)
    print(f"Manifest (with license per source) written to {outdir / 'manifest.json'}")


if __name__ == "__main__":
    main()
