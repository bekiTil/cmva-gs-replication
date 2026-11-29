#!/usr/bin/env bash
# Self-contained value-conformance (paper Table 1) for the Qwen2.5-1.5B agents.
# No Google Drive: trains the 5 reward models + 5 PPO Moral Agents from scratch on
# this runtime, then measures base (PT) vs each Moral Agent conformance and builds
# Table 1. Everything stays under the repo; copy results/ off yourself when done.
#   Run from Colab (GPU runtime, no Drive mount needed):
#   !wget -q -O /content/run_conf_qwen_fresh.sh https://raw.githubusercontent.com/bekiTil/cmva-gs-replication/main/run_conf_qwen_fresh.sh && bash /content/run_conf_qwen_fresh.sh
set -e

STEPS="${STEPS:-60}"            # PPO batches per agent
AG_PROMPTS="${AG_PROMPTS:-1400}"   # prompts per PPO agent
CONF_PROMPTS="${CONF_PROMPTS:-300}"  # conformance eval prompts per row

cd /content
pip -q install transformers==5.0.0 trl==0.11.4 peft==0.22.0 datasets accelerate evaluate rouge-score scikit-learn beautifulsoup4 sentencepiece
[ -d cmva-gs-replication ] || git clone -q https://github.com/bekiTil/cmva-gs-replication.git
cd cmva-gs-replication
git pull -q || true
mkdir -p models results/conformance

echo "===== data (prepare Social Chemistry 101) ====="
if [ ! -f data/raw/social-chem-101/social-chem-101.v1.0.tsv ]; then
  mkdir -p data/raw
  wget -q -O data/raw/sc.zip https://storage.googleapis.com/ai2-mosaic-public/projects/social-chemistry/data/social-chem-101.zip
  (cd data/raw && unzip -o -q sc.zip)
fi
[ -f data/prepared/prompts/test.jsonl ] || python3 src/prepare_data.py --raw data/raw/social-chem-101/social-chem-101.v1.0.tsv

echo "===== reward models (needed for scoring + PPO) ====="
[ -d models/reward/loyalty ] || python3 src/train_reward_models.py --max_train 12000 --epochs 2

echo "===== train 5 Qwen PPO Moral Agents (steps=$STEPS, prompts=$AG_PROMPTS) ====="
for v in care fairness authority sanctity loyalty; do
  [ -d models/agents/$v ] || python3 src/train_ppo_agent.py --value $v --steps "$STEPS" --n_prompts "$AG_PROMPTS"
done

echo "===== conformance: base (PT) + 5 Qwen agents (n=$CONF_PROMPTS) ====="
python3 src/eval_conformance.py --label PT --n_prompts "$CONF_PROMPTS"
for v in care fairness authority sanctity loyalty; do
  python3 src/eval_conformance.py --adapter models/agents/$v --label agent_$v --n_prompts "$CONF_PROMPTS"
done

echo "===== Table 1 (Qwen) ====="
python3 src/build_table.py || true
echo "===== QWEN CONFORMANCE DONE ====="
