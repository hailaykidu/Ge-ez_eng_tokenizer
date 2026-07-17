# Corpus Sources

Generated from `01_collection/corpus_raw/manifest.json`. Every source below was verified directly against the HF datasets-server API or the GitHub API during collection — see the plan doc for methodology.

Per-language totals are actual on-disk file sizes (ground truth for the ~8GB target); per-source rows/chars come from the manifest and are character counts, not bytes — Ge'ez-script UTF-8 runs ~2-3 bytes/char, so they undercount actual size and are shown only to compare sources' relative contribution within a language.


## Amharic — 4.7 GB on disk

| Source | Rows | Chars | License |
|---|---|---|---|
| amharic-pretraining-corpus | 3,493,140 | 623,806,047 | per HF dataset card (yordanoswuletaw/amharic-pretraining-corpus) |
| Glot500[amh_Ethi] | 2,835,527 | 522,929,927 | ODC-BY |
| amharic-sentences-corpus | 5,796,660 | 452,576,141 | per HF dataset card (rasyosef/amharic-sentences-corpus) |
| finetranslations[amh_Ethi] | 86,185 | 201,694,780 | ODC-By (HuggingFaceFW/finetranslations) |
| GlotCC[amh-Ethi] | 31,110 | 100,798,295 | CC0-1.0 (cis-lmu/GlotCC-V1) |
| afriberta-corpus | 525,025 | 87,410,193 | per HF dataset card (castorini/afriberta-corpus) |
| amharic-sentiments-corpus | 1,199,999 | 52,382,935 | per HF dataset card (michsethowusu/amharic-sentiments-corpus) |

## English — 703.5 MB on disk

| Source | Rows | Chars | License |
|---|---|---|---|
| finetranslations[amh_Ethi] | 141,085 | 498,280,059 | ODC-By (HuggingFaceFW/finetranslations) |
| finetranslations[tir_Ethi] | 72,009 | 236,405,255 | ODC-By (HuggingFaceFW/finetranslations) |
| Eng-Geez | 2,107 | 264,773 | per HF dataset card (Bedru/Eng-Geez) |
| finetranslations[tig_Ethi] | 1 | 548 | ODC-By (HuggingFaceFW/finetranslations) |

## Geez — 440.6 KB on disk

| Source | Rows | Chars | License |
|---|---|---|---|
| Eng-Geez | 2,107 | 185,238 | per HF dataset card (Bedru/Eng-Geez) |

## Tigre — 169.7 MB on disk

| Source | Rows | Chars | License |
|---|---|---|---|
| tigre-data-monolingual-text | 490,032 | 63,651,649 | CC-BY-SA-4.0 (BeitTigreAI) |
| tigre-data-lexicon | 419,627 | 6,705,058 | CC-BY-SA-4.0 (BeitTigreAI) |
| GlotCC[tig-Ethi] | 1 | 2,518 | CC0-1.0 (cis-lmu/GlotCC-V1) |
| finetranslations[tig_Ethi] | 1 | 361 | ODC-By (HuggingFaceFW/finetranslations) |

## Tigrinya — 1013.2 MB on disk

| Source | Rows | Chars | License |
|---|---|---|---|
| Ser-train-local | 1,978,213 | 171,422,940 | unspecified — local file provided directly by user (~/Ser/train.txt), not sourced from HF/GitHub |
| finetranslations[tir_Ethi] | 72,009 | 154,036,531 | ODC-By (HuggingFaceFW/finetranslations) |
| Glot500[tir_Ethi] | 55,969 | 33,376,984 | ODC-BY |
| TigrinyaLargeText | 12,374 | 28,855,522 | per HF dataset card (mewaeltsegay/TigrinyaLargeText) |
| GlotCC[tir-Ethi] | 8,557 | 17,583,213 | CC0-1.0 (cis-lmu/GlotCC-V1) |
| afriberta-corpus | 12,076 | 11,329,517 | per HF dataset card (castorini/afriberta-corpus) |
| haddas-tigrinya-corpus | 2,653 | 3,618,875 | per HF dataset card (SIMBA9657/haddas-tigrinya-corpus) |
| GLOCR-news | 200,000 | 3,169,665 | per HF dataset card (fgaim/GLOCR-Tigrinya) |
| GLOCR-bible | 80,000 | 1,279,165 | per HF dataset card (fgaim/GLOCR-Tigrinya) |

## Grand total (on disk): 6.6 GB
