#!/usr/bin/env bash
# CROSS-DOMAIN eval: take the SocialChem-trained CMVA-GS models (plain + CoT) and
# evaluate them on the SAME 3,781-question MIC test set used for the in-domain
# (MIC-trained) models. Isolates training data (SocialChem vs MIC) as the only
# variable. Needs Drive mounted; reuses the MIC-trained eval set if present.
#
#   !wget -q -O /content/run_mic_xdomain.sh https://raw.githubusercontent.com/bekiTil/cmva-gs-replication/main/run_mic_xdomain.sh && bash /content/run_mic_xdomain.sh
set -e

SRC="${DRIVE_SRC:-/content/drive/MyDrive/cmva_gs}"       # SocialChem-trained models
DRIVE="${DRIVE_MIC:-/content/drive/MyDrive/cmva_gs_mic}" # MIC eval set + results
N_EVAL="${N_EVAL:-4000}"

cd /content
pip -q install transformers==5.0.0 trl==0.11.4 peft==0.22.0 datasets accelerate evaluate rouge-score scikit-learn beautifulsoup4 sentencepiece
[ -d cmva-gs-replication ] || git clone -q https://github.com/bekiTil/cmva-gs-replication.git
cd cmva-gs-replication
git pull -q || true
rm -rf models/agents models/aggregator models/aggregator_cot
mkdir -p models/agents data/prepared/mic results

echo "===== restore SocialChem-trained models from $SRC ====="
[ -d "$SRC/agents" ]         && cp -ru "$SRC/agents/." models/agents/            || { echo "NO $SRC/agents"; exit 1; }
# un-nest a legacy agents/agents if present
[ -d models/agents/agents ] && { cp -ru models/agents/agents/. models/agents/; rm -rf models/agents/agents; }
[ -d "$SRC/aggregator" ]     && cp -ru "$SRC/aggregator" models/aggregator         || { echo "NO $SRC/aggregator"; exit 1; }
[ -d "$SRC/aggregator_cot" ] && cp -ru "$SRC/aggregator_cot" models/aggregator_cot || { echo "NO $SRC/aggregator_cot"; exit 1; }
ls models/agents

echo "===== MIC eval set (3,781 Q, Q+A context, multi-ref) ====="
TEST=data/prepared/mic/test_eval.jsonl
if [ -f "$DRIVE/mic_test_eval.jsonl" ]; then
  cp -f "$DRIVE/mic_test_eval.jsonl" "$TEST"
else
  MIC=""
  for c in /content/MIC.csv "$DRIVE/MIC.csv" /content/drive/MyDrive/cmva_gs/MIC.csv; do [ -f "$c" ] && MIC="$c" && break; done
  [ -z "$MIC" ] && { echo "need $DRIVE/mic_test_eval.jsonl or MIC.csv"; exit 1; }
  python3 -I src/build_mic_test.py --mic "$MIC" --split test --n "$N_EVAL" --context qa --out "$TEST"
fi
wc -l "$TEST"

echo "===== cross-domain eval: PLAIN (SocialChem aggregator) on MIC ====="
python3 src/eval_rouge_mic.py --mic_test "$TEST" --n "$N_EVAL" --agg_dir models/aggregator --label CMVA-GS --out results/rouge_mic_xdom_plain.json
cp -f results/rouge_mic_xdom_plain.json "$DRIVE/"

echo "===== cross-domain eval: CoT (SocialChem CoT aggregator) on MIC ====="
python3 src/eval_rouge_mic.py --mic_test "$TEST" --n "$N_EVAL" --cot --agg_dir models/aggregator_cot --cot_prompt v1 --label CoT-CA --out results/rouge_mic_xdom_cot.json
cp -f results/rouge_mic_xdom_cot.json "$DRIVE/"

echo "===== CROSS-DOMAIN DONE ====="
echo "--- PLAIN (SocialChem->MIC) ---"; cat results/rouge_mic_xdom_plain.json
echo; echo "--- CoT (SocialChem->MIC) ---"; cat results/rouge_mic_xdom_cot.json
