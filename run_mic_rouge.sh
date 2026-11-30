#!/usr/bin/env bash
# ROUGE on the MIC (Moral Integrity Corpus) test set -- the corpus the CMVA-GS
# paper reports Figure 2 on -- for 100 questions, multi-reference (paper-style).
#
# Needs: Google Drive mounted at /content/drive (the trained aggregator + agents
# live there), and MIC.csv available at /content/MIC.csv or on Drive.
#
#   # 1) mount Drive (approve the popup), 2) upload MIC.csv to /content, then:
#   !wget -q -O /content/run_mic_rouge.sh https://raw.githubusercontent.com/bekiTil/cmva-gs-replication/main/run_mic_rouge.sh && bash /content/run_mic_rouge.sh
set -e

DRIVE="${DRIVE_DIR:-/content/drive/MyDrive/cmva_gs}"
N="${N:-100}"
COT="${COT:-0}"   # COT=1 -> evaluate the Chain-of-Thought aggregator (CoT-CA)

cd /content
pip -q install transformers==5.0.0 trl==0.11.4 peft==0.22.0 datasets accelerate evaluate rouge-score scikit-learn beautifulsoup4 sentencepiece
[ -d cmva-gs-replication ] || git clone -q https://github.com/bekiTil/cmva-gs-replication.git
cd cmva-gs-replication
git pull -q || true
mkdir -p models data/prepared/mic results

echo "===== restore agents + aggregator from Drive ====="
[ -d models/agents ]     || { [ -d "$DRIVE/agents" ]     && cp -ru "$DRIVE/agents" models/agents         || { echo "NO agents on Drive"; exit 1; }; }
[ -d models/aggregator ] || { [ -d "$DRIVE/aggregator" ] && cp -ru "$DRIVE/aggregator" models/aggregator || { echo "NO aggregator on Drive"; exit 1; }; }
ls models/agents; ls models/aggregator | head

echo "===== get MIC test set ($N questions, multi-reference) ====="
if [ -f "$DRIVE/mic_test100.jsonl" ]; then
  echo "Using prebuilt test set from Drive"
  cp -f "$DRIVE/mic_test100.jsonl" data/prepared/mic/test100.jsonl
else
  MIC=""
  for c in /content/MIC.csv "$DRIVE/MIC.csv" /content/cmva-gs-replication/MIC.csv; do
    [ -f "$c" ] && MIC="$c" && break
  done
  [ -z "$MIC" ] && { echo "No $DRIVE/mic_test100.jsonl and no MIC.csv found. Put either on Drive."; exit 1; }
  echo "Building from MIC.csv: $MIC"
  python3 -I src/build_mic_test.py --mic "$MIC" --split test --n "$N" --out data/prepared/mic/test100.jsonl
fi
wc -l data/prepared/mic/test100.jsonl

if [ "$COT" = "1" ]; then
  [ -d models/aggregator_cot ] || { [ -d "$DRIVE/aggregator_cot" ] && cp -ru "$DRIVE/aggregator_cot" models/aggregator_cot || { echo "NO aggregator_cot on Drive"; exit 1; }; }
  echo "===== ROUGE on MIC (PT base + CoT-CA aggregator) ====="
  python3 src/eval_rouge_mic.py --mic_test data/prepared/mic/test100.jsonl --n "$N" \
          --cot --agg_dir models/aggregator_cot --label CoT-CA --out results/rouge_mic_cot.json
  cp -f results/rouge_mic_cot.json "$DRIVE/rouge_mic_cot.json" 2>/dev/null || true
else
  echo "===== ROUGE on MIC (PT base + CMVA-GS plain aggregator) ====="
  python3 src/eval_rouge_mic.py --mic_test data/prepared/mic/test100.jsonl --n "$N"
  cp -f results/rouge_mic.json "$DRIVE/rouge_mic.json" 2>/dev/null || true
fi
echo "===== MIC ROUGE DONE ====="
