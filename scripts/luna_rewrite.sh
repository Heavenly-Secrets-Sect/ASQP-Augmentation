#!/bin/bash
# Third pool: the training reviews rewritten by GPT-6 Luna (experiments/PREREG_qr_second_generator_2026-12-27.md). Runs locally, key and spend cap from .env.
#   bash scripts/luna_rewrite.sh <vi|rest|laptop> <output folder> [--max_calls N]      the same command continues from the cached answers
set -e
cd "$(dirname "$0")/.."
d=$1; out=$2; shift 2
case $d in
  vi) a="--n 20000 --max_words 80";;
  rest) a="--n 14300 --max_words 110 --lang en --domain restaurant";;
  laptop) a="--n 27500 --max_words 110 --lang en --domain laptop";;
  *) echo "unknown dataset $d"; exit 2;;
esac
[ "$d" = vi ] || a="$a --train_path data/acos/$d/train.jsonl --dev_path data/acos/$d/dev.jsonl --test_path data/acos/$d/test.jsonl"
mkdir -p "$out"
exec python3 -u src/aug/synth_reviews.py --mode infill --out "$out/${d}_infill.jsonl" $a --llm_model gpt-6-luna --llm_temperature 1.0 --latin_only "$@"
