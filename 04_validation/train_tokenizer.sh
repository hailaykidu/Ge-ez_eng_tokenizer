#!/usr/bin/env bash
# Trains the shared SentencePiece Unigram tokenizer on the temperature-sampled
# corpus produced by 03_balancing/build_sampled_corpus.py.
#
# byte_fallback=true matters here specifically: Bilin/Blin (byn) has no
# collected corpus at all (see 01_collection/geez_corpus_collector.py and
# SOURCES.md for why), so byte_fallback is what lets the tokenizer still
# represent Bilin text at all -- via raw byte tokens -- instead of emitting
# UNK for every character.
set -euo pipefail

INPUT="${1:-../03_balancing/combined_sampled.txt}"
MODEL_PREFIX="${2:-geez_en_shared}"
VOCAB_SIZE="${3:-64000}"

../.venv/bin/python -c "
import sentencepiece as spm
spm.SentencePieceTrainer.train(
    input='${INPUT}',
    model_prefix='${MODEL_PREFIX}',
    vocab_size=${VOCAB_SIZE},
    model_type='unigram',
    character_coverage=0.9999,
    byte_fallback=True,
    input_sentence_size=5_000_000,
    shuffle_input_sentence=True,
)
"

echo "Trained ${MODEL_PREFIX}.model / ${MODEL_PREFIX}.vocab"
echo "Next: python validate_tokenizer.py --model ${MODEL_PREFIX}.model"
