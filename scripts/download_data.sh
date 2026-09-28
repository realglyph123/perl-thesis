#!/usr/bin/env bash
# Downloads the raw benchmarks from Hugging Face into data/raw/ (~610 MB).
set -euo pipefail
cd "$(dirname "$0")/.."
HF=.venv/bin/hf

"$HF" download hotpotqa/hotpot_qa --repo-type dataset \
  --include "distractor/*" --local-dir data/raw/hotpotqa
"$HF" download bdsaglam/musique --repo-type dataset \
  --include "musique_ans_v1.0_*" --local-dir data/raw/musique
