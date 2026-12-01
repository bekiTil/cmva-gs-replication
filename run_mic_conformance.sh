#!/usr/bin/env bash
# VALUE-CONFORMANCE on MIC (the metric that values moral alignment, not word overlap).
# Scores base + plain CMVA-GS + CoT-CA with the MIC reward models: mean P(the answer
# follows the question's moral value). The MIC reward models are the fixed JUDGE for
# every system, so in-domain and cross-domain models are compared on one yardstick.
#
#   in-domain (MIC-trained models, default):
#     !wget -q -O /content/run_mic_conformance.sh https://raw.githubusercontent.com/bekiTil/cmva-gs-replication/main/run_mic_conformance.sh && bash /content/run_mic_conformance.sh
#   cross-domain (SocialChem-trained models):
#     !wget ... && DRIVE_SRC=/content/drive/MyDrive/cmva_gs bash /content/run_mic_conformance.sh
set -e

DRIVE="/content/drive/MyDrive/cmva_gs_mic"            # reward (judge) + test set + results
SRC="${DRIVE_SRC:-$DRIVE}"                            # models to evaluate (default: in-domain)
N_EVAL="${N_EVAL:-4000}"
TAG="$([ "$SRC" = "$DRIVE" ] && echo indomain || echo xdomain)"

cd /content
pip -q install transformers==5.0.0 trl==0.11.4 peft==0.22.0 datasets accelerate evaluate rouge-score scikit-learn beautifulsoup4 sentencepiece
[ -d cmva-gs-replication ] || git clone -q https://github.com/bekiTil/cmva-gs-replication.git
cd cmva-gs-replication
git pull -q || true
rm -rf models; mkdir -p models/agents data/prepared/mic results

echo "===== judge: MIC reward models (from $DRIVE) ====="
cp -ru "$DRIVE/reward" models/reward || { echo "NO $DRIVE/reward"; exit 1; }

echo "===== models to evaluate: $SRC (tag=$TAG) ====="
cp -ru "$SRC/agents/." models/agents/            || { echo "NO $SRC/agents"; exit 1; }
[ -d models/agents/agents ] && { cp -ru models/agents/agents/. models/agents/; rm -rf models/agents/agents; }
cp -ru "$SRC/aggregator" models/aggregator         || { echo "NO $SRC/aggregator"; exit 1; }
cp -ru "$SRC/aggregator_cot" models/aggregator_cot || { echo "NO $SRC/aggregator_cot"; exit 1; }
ls models/agents

echo "===== test set ====="
TEST=data/prepared/mic/test_eval.jsonl
cp -f "$DRIVE/mic_test_eval.jsonl" "$TEST" 2>/dev/null || { echo "NO $DRIVE/mic_test_eval.jsonl"; exit 1; }
wc -l "$TEST"

echo "===== value-conformance: base + plain + CoT ($TAG) ====="
python3 src/eval_conformance_mic.py --mic_test "$TEST" --n "$N_EVAL" \
        --agg_dir models/aggregator --agg_cot_dir models/aggregator_cot \
        --out "results/conformance_mic_${TAG}.json"
cp -f "results/conformance_mic_${TAG}.json" "$DRIVE/"
echo "===== CONFORMANCE DONE ($TAG) ====="
cat "results/conformance_mic_${TAG}.json"
