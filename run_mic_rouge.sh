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

echo "===== ROUGE on MIC (PT base + CMVA-GS plain aggregator) ====="
python3 src/eval_rouge_mic.py --mic_test data/prepared/mic/test100.jsonl --n "$N"

# persist the result json to Drive
cp -f results/rouge_mic.json "$DRIVE/rouge_mic.json" 2>/dev/null || true
echo "===== MIC ROUGE DONE ====="
