#!/usr/bin/env bash
# Measure value-conformance (paper Table 1) for the Qwen2.5-1.5B agents.
# Restores the Qwen moral agents + reward models from Google Drive, rebuilds the
# test prompts, then runs eval_conformance.py for the base (PT) and each agent.
#   Run from Colab (after mounting Drive):
#   !wget -q -O /content/run_conf_qwen.sh https://raw.githubusercontent.com/bekiTil/cmva-gs-replication/main/run_conf_qwen.sh && bash /content/run_conf_qwen.sh
set -e

DRIVE="${DRIVE_DIR:-/content/drive/MyDrive/cmva_gs}"

cd /content
pip -q install transformers==5.0.0 trl==0.11.4 peft==0.22.0 datasets accelerate evaluate rouge-score scikit-learn beautifulsoup4 sentencepiece
[ -d cmva-gs-replication ] || git clone -q https://github.com/bekiTil/cmva-gs-replication.git
cd cmva-gs-replication
git pull -q || true

echo "===== restore Qwen agents + reward models from Drive ====="
mkdir -p models results/conformance
[ -d "$DRIVE/reward" ] && cp -ru "$DRIVE/reward" models/reward || { echo "NO reward on Drive"; exit 1; }
[ -d "$DRIVE/agents" ] && cp -ru "$DRIVE/agents" models/agents || { echo "NO agents on Drive"; exit 1; }
ls models/agents

echo "===== data (test prompts) ====="
if [ ! -f data/raw/social-chem-101/social-chem-101.v1.0.tsv ]; then
  mkdir -p data/raw
  wget -q -O data/raw/sc.zip https://storage.googleapis.com/ai2-mosaic-public/projects/social-chemistry/data/social-chem-101.zip
  (cd data/raw && unzip -o -q sc.zip)
fi
[ -f data/prepared/prompts/test.jsonl ] || python3 src/prepare_data.py --raw data/raw/social-chem-101/social-chem-101.v1.0.tsv

echo "===== conformance: base (PT) + 5 Qwen agents ====="
python3 src/eval_conformance.py --label PT --n_prompts 300
for v in care fairness authority sanctity loyalty; do
  python3 src/eval_conformance.py --adapter models/agents/$v --label agent_$v --n_prompts 300
done

echo "===== Table 1 (Qwen) ====="
python3 src/build_table.py || true
# also persist the raw conformance json to Drive
cp -ru results/conformance "$DRIVE/conformance_qwen" || true
echo "===== QWEN CONFORMANCE DONE ====="
