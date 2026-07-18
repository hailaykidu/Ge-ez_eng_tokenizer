# GeezTokenizer

A shared [SentencePiece](https://github.com/google/sentencepiece) **Unigram**
tokenizer for Ge'ez-script languages (Amharic, Tigrinya, Tigre, Classical
Ge'ez) plus English.

Trained model: **[Hailay/geez-en-shared-tokenizer](https://huggingface.co/Hailay/geez-en-shared-tokenizer)** on the Hugging Face Hub.
Try it in your browser: **[The Ge'ez Tokenizer Playground](https://huggingface.co/spaces/Hailay/geez-tokenizer-playground)** — see [Playground](#playground) below.

## Context

This project continues the author's own published research:
**["MoVoC: Morphology-Aware Subword Construction for Ge'ez Script Languages"](https://arxiv.org/abs/2509.08812)**
(Teklehaymanot, Fazlija, Nejdl — L3S Research Center; code/data at
[github.com/hailaykidu/MoVoC](https://github.com/hailaykidu/MoVoC)). That
paper targeted the same four Ge'ez-script languages and hit the same wall
this project had to solve: *"Due to the absence of analyzers and corpora
[for Ge'ez and Tigre] ... we did not get data for BPE training."* Everything
here — the source list, the byte caps, the balancing tradeoffs — exists
because that scarcity is real and was independently reverified against
Hugging Face, GitHub, and academic sources rather than assumed.

The original target was an ~8GB combined corpus across the four Ge'ez-script
languages. That target is **not evenly achievable**: Amharic and Tigrinya can
supply GB-scale real text; Tigre tops out in the low hundreds of MB; Ge'ez
tops out at a few MB, full stop, no matter how much searching is done. See
[Known Limitations](#known-limitations).

## Concepts

A few terms used throughout this repo, for readers who haven't worked with
subword tokenization before:

- **SentencePiece Unigram model.** Unlike [BPE](https://arxiv.org/abs/1508.07909)
  (which greedily merges the most frequent adjacent symbol pairs), a
  [Unigram language model tokenizer](https://arxiv.org/abs/1804.10959) starts
  from a large candidate vocabulary and iteratively prunes it down to the
  target size by removing the pieces that least reduce the corpus likelihood.
  It tends to produce more linguistically coherent subwords than BPE for
  morphologically rich languages — see the `አልሰበሩም` example under
  [Results](#results-current-run) below, where it kept a verb root intact
  where BPE (per the MoVoC paper) fragmented it.
- **`byte_fallback`.** A SentencePiece option where any character not
  covered by the trained vocabulary falls back to raw UTF-8 byte tokens
  instead of `<unk>`. This is what lets the tokenizer encode Bilin
  losslessly even though **zero Bilin training text exists anywhere** (see
  Limitations) — it can't segment Bilin meaningfully, but it never has to
  drop or corrupt it either.
- **Temperature-sampled balancing / oversampling.** When combining corpora of
  very different sizes (Amharic: 12.19M lines vs. Ge'ez: 1,813 lines), naively
  concatenating them would make the tiny languages statistically invisible to
  the tokenizer. Temperature sampling draws `p_l ∝ n_l^alpha` lines from each
  language (`alpha < 1` flattens the distribution), oversampling small
  languages with replacement so they still meaningfully influence which
  subwords make it into the shared vocabulary. See
  [Phase 3](#3-balancing) for the exact tradeoff this produces here.
- **MinHash near-duplicate deduplication.** A locality-sensitive hashing
  technique for finding near-identical text without doing an expensive
  all-pairs comparison: each line is reduced to a small signature (here, 6
  hash values over word 3-shingles) such that near-duplicate lines are likely
  to produce the same signature. See [Phase 2](#2-cleaning) for why the
  standard textbook version had to be rewritten for speed here.
- **Script-consistency filtering.** Checking what fraction of a line's
  alphabetic characters fall in the
  [Ethiopic Unicode block](https://en.wikipedia.org/wiki/Ethiopic_(Unicode_block))
  (U+1200–U+137F etc.), to catch text that leaked into an Amharic/Tigrinya/
  Tigre/Ge'ez file but is actually mostly English or another script — see
  [Phase 2](#2-cleaning).

## Pipeline

Four phases, run in order:

```
01_collection/   -> raw per-language .txt pulled from HF/GitHub/local sources
02_cleaning/     -> dedup + normalize + script-consistency filter
03_balancing/    -> temperature-sampled combined training file
04_validation/   -> train the SentencePiece model, then check its quality
```

### 1. Collection

```bash
cd 01_collection
../.venv/bin/python geez_corpus_collector.py --outdir ./corpus_raw
```

Pulls from the sources below (full per-source rows/chars/license breakdown
in [`SOURCES.md`](SOURCES.md)):

| Language | Source | Link |
|---|---|---|
| Amharic | afriberta-corpus | [huggingface.co/datasets/castorini/afriberta-corpus](https://huggingface.co/datasets/castorini/afriberta-corpus) |
| Amharic | amharic-sentiments-corpus | [huggingface.co/datasets/michsethowusu/amharic-sentiments-corpus](https://huggingface.co/datasets/michsethowusu/amharic-sentiments-corpus) |
| Amharic | amharic-sentences-corpus | [huggingface.co/datasets/rasyosef/amharic-sentences-corpus](https://huggingface.co/datasets/rasyosef/amharic-sentences-corpus) |
| Amharic | amharic-pretraining-corpus | [huggingface.co/datasets/yordanoswuletaw/amharic-pretraining-corpus](https://huggingface.co/datasets/yordanoswuletaw/amharic-pretraining-corpus) |
| Amharic, Tigrinya, Tigre | Glot500 | [huggingface.co/datasets/cis-lmu/Glot500](https://huggingface.co/datasets/cis-lmu/Glot500) |
| Amharic, Tigrinya, Tigre | GlotCC-V1 | [huggingface.co/datasets/cis-lmu/GlotCC-V1](https://huggingface.co/datasets/cis-lmu/GlotCC-V1) |
| Amharic, Tigrinya, Tigre, English | finetranslations | [huggingface.co/datasets/HuggingFaceFW/finetranslations](https://huggingface.co/datasets/HuggingFaceFW/finetranslations) |
| Tigrinya | GLOCR-Tigrinya | [huggingface.co/datasets/fgaim/GLOCR-Tigrinya](https://huggingface.co/datasets/fgaim/GLOCR-Tigrinya) |
| Tigrinya | tigrinya-squad | [huggingface.co/datasets/fgaim/tigrinya-squad](https://huggingface.co/datasets/fgaim/tigrinya-squad) |
| Tigrinya | TigrinyaLargeText | [huggingface.co/datasets/mewaeltsegay/TigrinyaLargeText](https://huggingface.co/datasets/mewaeltsegay/TigrinyaLargeText) |
| Tigrinya | haddas-tigrinya-corpus | [huggingface.co/datasets/SIMBA9657/haddas-tigrinya-corpus](https://huggingface.co/datasets/SIMBA9657/haddas-tigrinya-corpus) |
| Tigrinya | `~/Ser/train.txt` (local) | 1.98M lines, license unspecified — see note below |
| Tigre | tigre-data-lexicon | [huggingface.co/datasets/BeitTigreAI/tigre-data-lexicon](https://huggingface.co/datasets/BeitTigreAI/tigre-data-lexicon) |
| Tigre | tigre-data-monolingual-text | [huggingface.co/datasets/BeitTigreAI/tigre-data-monolingual-text](https://huggingface.co/datasets/BeitTigreAI/tigre-data-monolingual-text) |
| Ge'ez | Eng-Geez | [huggingface.co/datasets/Bedru/Eng-Geez](https://huggingface.co/datasets/Bedru/Eng-Geez) |

A few things this script does that aren't obvious from reading it casually:

- **Byte-capped streaming for anything web-crawl-derived** (`GlotCC-V1`,
  `finetranslations`, `amharic-pretraining-corpus`). One of these tried to
  pull **42GB** on a first attempt before capping was added — streaming + a
  hard byte cap is what keeps a single source from blowing the whole budget.
- **`fetch_tigre()` loads `BeitTigreAI/tigre-data-monolingual-text` with an
  explicit `data_files="data.parquet"`** — the repo's own HF auto-format
  detection is broken (it ships a broken `arrow_format/` dump alongside the
  working parquet file), so the default `load_dataset(repo, split="train")`
  call silently returns garbage columns instead of erroring.
- **[`davidstap/biblenlp-corpus-mmteb`](https://huggingface.co/datasets/davidstap/biblenlp-corpus-mmteb)
  was deliberately dropped**, not just left out. Its own docstring (now
  removed) claimed it was "the main source for tig/byn/gez text" — that's
  checked and false: none of its 828 actual configs match any of the five
  languages here.
- **GlotCC rows are filtered on their own `identification-prob` field**
  (≥0.5) before being kept, specifically because automatic language-ID on
  CommonCrawl data is known to confuse Tigre with the much more common
  Tigrinya (shared script, heavy cognate overlap).
- **`~/Ser/train.txt`** (1.98M lines of real Tigrinya prose, already on this
  machine) is mixed directly into `corpus_raw/tigrinya.txt` — not every
  source in `SOURCES.md` comes from the collector script; this one was
  appended by hand and recorded in `manifest.json` as `"Ser-train-local"`
  with license `unspecified — local file provided directly by user`.

Output: `corpus_raw/{amharic,tigrinya,tigre,geez,english}.txt`,
`collection_stats.json`, `manifest.json`.

### 2. Cleaning

```bash
cd 02_cleaning
../.venv/bin/python clean_corpus.py --indir ../01_collection/corpus_raw --outdir ./corpus_clean
```

Per language: NFC normalize, strip control chars, length-filter
(3–10,000 chars/line), exact dedup, then near-duplicate dedup via MinHash
(see [Concepts](#concepts)).

**Why the MinHash is word-shingle-based with cheap arithmetic permutations,
not the textbook character-shingle-with-N-independent-hashes version:** the
first implementation (character 5-grams, 32 independent `hashlib.md5` calls
per shingle) was benchmarked and would have taken hours-to-days on the
16M-line Amharic file. The version actually used hashes each shingle **once**
with `zlib.crc32` and derives the other 5 hash functions via cheap integer
arithmetic on that single hash — same MinHash idea, ~1000x cheaper. Full run
on the real corpus: ~30 minutes total, dominated by the 16M-line Amharic file.

Lines in the four Ge'ez-script languages that fall below 30% Ethiopic-block
character ratio get written to `{lang}_flagged.txt` instead of the main
output — this is what caught English museum-credit lists and mixed-script
lines that had leaked in from web-crawl sources (spot-checked, not just
assumed correct).

Output: `corpus_clean/{lang}.txt`, `corpus_clean/{lang}_flagged.txt`,
`cleaning_report.json`.

### 3. Balancing

```bash
cd 03_balancing
../.venv/bin/python build_sampled_corpus.py --indir ../02_cleaning/corpus_clean --outdir . \
    --target-lines-per-lang 33532067
```

Temperature sampling, `p_l ∝ n_l^alpha` (default `alpha=0.3`), so Tigre/Ge'ez
get oversampled relative to Amharic/Tigrinya instead of being drowned out
(see [Concepts](#concepts)).

**The `--target-lines-per-lang` value matters and isn't the default.** With
`target = max(counts)` (the naive default), Amharic — the language with the
*most* real data — gets cut to 36% of what's available, because its own
share of the fixed budget is less than 1.0 once four other languages are
splitting the same pool. The value used here (`33532067`) is calibrated so
Amharic keeps 100% of its 12.19M cleaned lines; the unavoidable cost of that
choice is that Ge'ez's ~1,800 sentences each get repeated **~478 times** in
the resulting file. Lowering the target reduces Ge'ez's repetition but cuts
into Amharic; there is no setting that avoids both under a pure power-law
formula — the two are mathematically coupled, not independent knobs.

Output: `combined_sampled.txt` (33.5M lines, ~9.3GB).

### 4. Validation

```bash
cd 04_validation
bash train_tokenizer.sh ../03_balancing/combined_sampled.txt geez_en_shared 120000
../.venv/bin/python validate_tokenizer.py --model geez_en_shared.model
```

Trains a SentencePiece Unigram model (`byte_fallback=true`,
`character_coverage=0.9999`), then checks per-language fertility,
compression, UNK rate, and round-trip reconstruction, plus a qualitative
check against the specific morphologically-hard words the MoVoC paper used
to show BPE fragmenting verb roots.

**If you see a nonzero "roundtrip failure rate" in `report.md`, that is not
data corruption.** It's SentencePiece's default normalizer doing exactly
what it's supposed to (e.g. a real ellipsis character `…` gets normalized to
three ASCII dots `...`; a leading BOM gets stripped) — `decode(encode(x))`
reflects the *normalized* form, not raw input bytes. See the report for the
specific spot-checked examples that established this.

Output: `geez_en_shared.model`, `geez_en_shared.vocab`, `report.md`.

## Results (current run)

- Vocab size: **120,000**
- 0% UNK rate across all five languages
- Fertility 1.2–1.4 tokens/word, compression 2.8–5.0 chars/token
- `አልሰበሩም` segments as `['▁አል', 'ሰበሩ', 'ም']` — keeps the verb root `ሰበሩ`
  intact as one piece, unlike the fragmented BPE example (`አል/ሰ/በሩ/ም`) shown
  in the [MoVoC paper](https://arxiv.org/abs/2509.08812) for the same word

Full numbers: [`04_validation/report.md`](04_validation/report.md). Full
source-by-source breakdown with licenses: [`SOURCES.md`](SOURCES.md).
Trained model on the Hub:
[Hailay/geez-en-shared-tokenizer](https://huggingface.co/Hailay/geez-en-shared-tokenizer).

## Playground

**[The Ge'ez Tokenizer Playground](https://huggingface.co/spaces/Hailay/geez-tokenizer-playground)**
(source: [`space/`](space/)) is a static, client-side-only HF Space — nothing
is sent to a server. It runs the actual trained tokenizer via
[Transformers.js](https://github.com/huggingface/transformers.js) (WASM in
the browser) and compares it live against 8 standard tokenizers via
[js-tiktoken](https://github.com/dqbd/tiktoken) and Hub-hosted
`tokenizer.json` files:

| Tokenizer | Loaded via |
|---|---|
| GPT-4 / GPT-3.5 (`cl100k_base`) | js-tiktoken |
| GPT-4o (`o200k_base`) | js-tiktoken |
| GPT-2 (`gpt2`) | js-tiktoken |
| Codex / GPT-3 (`p50k_base`) | js-tiktoken |
| Gemma | [`Xenova/gemma-tokenizer`](https://huggingface.co/Xenova/gemma-tokenizer) |
| T5 | [`Xenova/t5-small`](https://huggingface.co/Xenova/t5-small) |
| Mistral | [`Xenova/mistral-tokenizer-v3`](https://huggingface.co/Xenova/mistral-tokenizer-v3) |
| LLaMA 3 | [`Xenova/llama3-tokenizer`](https://huggingface.co/Xenova/llama3-tokenizer) |
| Grok-1 | [`Xenova/grok-1-tokenizer`](https://huggingface.co/Xenova/grok-1-tokenizer) |

**Why the Xenova mirrors instead of the official repos:** most official repos
(Llama, Mistral, Gemma) are gated on the Hub, which doesn't work for anonymous
browser visitors fetching files with no auth token. `google-t5/t5-base`
isn't gated but is also missing a `tokenizer_config.json` entirely and fails
to load via `AutoTokenizer` — `Xenova/t5-small` has both required files.
Every repo above was individually checked (ungated + has `tokenizer.json` +
`tokenizer_config.json`) and test-loaded in a real headless browser before
being wired in, not assumed to work from the model name alone.

Features:
- **Token count comparison bars** — all 9 tokenizers' counts for the same
  input, side by side, updating live as you type.
- **Detailed side-by-side view** — the Ge'ez tokenizer vs. one selected
  standard tokenizer, with colored token chips.
- **Text / Token IDs / Hide** display toggle for the detailed view (matches
  [Xenova/the-tokenizer-playground](https://huggingface.co/spaces/Xenova/the-tokenizer-playground)'s
  UX).
- **`<unk>`-ratio warning.** Some standard tokenizers report a *lower* token
  count on Ge'ez-script text not because they're efficient, but because they
  can't represent it at all and collapse runs of untranslatable characters
  into a handful of `<unk>` tokens. Concretely: T5 shows 8 tokens for a short
  Amharic sentence where the Ge'ez tokenizer needs 9 — but 4 of those 8 are
  literal `<unk>`. Reporting "8 tokens" without context would make T5 look
  *better* than it is. The Playground checks each standard tokenizer's own
  `unk_token_id` and shows a ⚠️ warning with the actual `<unk>` percentage
  whenever it exceeds 20%, both in the comparison bars and the detailed view.
  (This check doesn't apply to the tiktoken-based entries — byte-level BPE
  has no `<unk>` concept, since it can always fall back to raw bytes.)

## Known Limitations

- **Bilin (byn) has zero collected corpus.** Checked and confirmed absent
  from every broad-coverage source available: HF Hub search,
  [GlotCC-V1](https://huggingface.co/datasets/cis-lmu/GlotCC-V1) (1,255
  configs), [finetranslations](https://huggingface.co/datasets/HuggingFaceFW/finetranslations)
  (533 configs), [biblenlp-corpus-mmteb](https://huggingface.co/datasets/davidstap/biblenlp-corpus-mmteb)
  (828 configs), and GitHub. The tokenizer can still encode Bilin text
  losslessly via `byte_fallback`, but it has no dedicated subword coverage
  for it — see the Bilin check at the bottom of
  [`report.md`](04_validation/report.md).
- **Ge'ez has essentially one usable source**,
  [`Bedru/Eng-Geez`](https://huggingface.co/datasets/Bedru/Eng-Geez) (2,107
  sentence pairs). This is a genuine, documented data-scarcity constraint —
  independently reconfirmed here and consistent with the
  [MoVoC paper](https://arxiv.org/abs/2509.08812)'s own reported limitation
  for the same two languages.
- **Tigre text from CommonCrawl-derived sources (GlotCC, finetranslations)
  is unreliable** — automatic language-ID conflates it with Tigrinya.
  [`BeitTigreAI/tigre-data-monolingual-text`](https://huggingface.co/datasets/BeitTigreAI/tigre-data-monolingual-text)
  (490K rows, a dedicated Tigre-specific release) is the trustworthy source;
  the CommonCrawl configs are kept only as a filtered
  (`identification-prob ≥ 0.5`), supplementary addition.
- **`madlad-400`, `mc4`, `OSCAR-2301`, and old-style `Glot500` script-based
  loading all fail** in the currently pinned `datasets` version, or are
  gated behind terms acceptance. These are left in the collector as
  documented failures (each prints why) rather than silently removed, in
  case a future `datasets` version or accepted access re-enables them.

## Related work

- [MoVoC](https://github.com/hailaykidu/MoVoC) / [paper](https://arxiv.org/abs/2509.08812) — the prior work this project continues
- [HornMT](https://github.com/asmelashteka/HornMT) — Horn-of-Africa MT benchmark data referenced during research (Amharic/Tigrinya/English news snippets, already vendored under `TigrinyaTokenizer/.../HornMT/data/` on this machine)
- [BibleNLP/ebible](https://github.com/BibleNLP/ebible) — checked as a candidate Ge'ez/Tigre source during research; not currently wired into the collector
