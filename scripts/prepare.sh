#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
city=${1:?Usage: bash scripts/prepare.sh CITY}
case "$city" in
    Beijing|Shanghai) dataset=Gaode ;;
    Singapore|NYC) dataset=OSM ;;
    *) echo 'Expected Beijing, Shanghai, Singapore or NYC' >&2; exit 2 ;;
esac
export PYTHONUTF8=1
export PYTHONHASHSEED=42
python=${PYTHON:-python}
"$python" preprocess/preprocess.py --city "$city"
if [[ ! -s "data/$dataset/projected/$city/district_desc_keywords_kmeans.txt" ]]; then
    : "${OPENAI_API_KEY:?Provide a keyword file or set OPENAI_API_KEY}"
    : "${SUBURBAN_OPENAI_MODEL:?Specify a compatible model}"
    "$python" preprocess/GPT_get_keywords.py --city "$city"
fi
"$python" preprocess/BM25_filtering_keywordKmeans.py --city "$city"
"$python" preprocess/preprocess.py --city "$city" --poi_mode filtered
"$python" baselines/BERT/BERT_encode.py --city "$city" --mode filtered
