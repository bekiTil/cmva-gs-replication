#!/usr/bin/env bash
# Value-conformance (paper Table 1) for the MIC-TRAINED moral agents: base (PT) vs
# each agent on its own value, judged by the MIC reward models on MIC test prompts.
# Mirrors the SocialChem Table 1, but everything (agents + reward judge + prompts)
# is from MIC -- so it reports the in-domain agents the faithful MIC replication uses.
#
#   !wget -q -O /content/run_mic_agent_conf.sh https://raw.githubusercontent.com/bekiTil/cmva-gs-replication/main/run_mic_agent_conf.sh && bash /content/run_mic_agent_conf.sh
set -e

DRIVE="/content/drive/MyDrive/cmva_gs_mic"
N_PROMPTS="${N_PROMPTS:-300}"

cd /content
pip -q install transformers==5.0.0 trl==0.11.4 peft==0.22.0 datasets accelerate evaluate rouge-score scikit-learn beautifulsoup4 sentencepiece
[ -d cmva-gs-replication ] || git clone -q https://github.com/bekiTil/cmva-gs-replication.git
cd cmva-gs-replication
git pull -q || true
rm -rf models; mkdir -p models/agents results/conformance data/prepared

echo "===== restore MIC reward models (judge) + MIC agents ====="
cp -ru "$DRIVE/reward" models/reward || { echo "NO $DRIVE/reward"; exit 1; }
cp -ru "$DRIVE/agents/." models/agents/ || { echo "NO $DRIVE/agents"; exit 1; }
[ -d models/agents/agents ] && { cp -ru models/agents/agents/. models/agents/; rm -rf models/agents/agents; }
ls models/agents

echo "===== MIC prompts (test) ====="
MIC=""
for c in /content/MIC.csv "$DRIVE/MIC.csv" /content/drive/MyDrive/cmva_gs/MIC.csv; do [ -f "$c" ] && MIC="$c" && break; done
[ -z "$MIC" ] && { echo "MIC.csv not found"; exit 1; }
[ -f data/prepared/prompts/test.jsonl ] || python3 -I src/prepare_data_mic.py --mic "$MIC"

echo "===== conformance: base (PT) + 5 MIC agents (n=$N_PROMPTS) ====="
python3 src/eval_conformance.py --label PT --n_prompts "$N_PROMPTS"
for v in care fairness authority sanctity loyalty; do
  python3 src/eval_conformance.py --adapter models/agents/$v --label agent_$v --n_prompts "$N_PROMPTS"
done

echo "===== Table 1 (MIC-trained agents) ====="
python3 src/build_table.py || true
cp -ru results/conformance "$DRIVE/conformance_mic_agents" 2>/dev/null || true
cp -f results/table1.json "$DRIVE/table1_mic.json" 2>/dev/null || true
echo "===== MIC AGENT CONFORMANCE DONE ====="
