#!/usr/bin/env bash
# FAITHFUL MIC replication: train the WHOLE pipeline on the Moral Integrity Corpus
# (5 reward models -> 5 PPO moral agents -> N_TRAIN candidate cache -> plain + CoT
# aggregators) and evaluate on N_EVAL MIC test questions (multi-reference, the way
# the paper scores). Resumable + checkpointed to Google Drive: re-run the same cell
# after a disconnect and it skips finished stages.
#
# Needs: Drive mounted; MIC.csv at /content/MIC.csv or $DRIVE_MIC/MIC.csv.
# Optional done-notification (no credentials): set NTFY_TOPIC (a phone push via the
# free ntfy.sh app) and/or EMAIL (ntfy forwards a message to that address).
#
#   # after mounting Drive:
#   !wget -q -O /content/run_mic_full.sh https://raw.githubusercontent.com/bekiTil/cmva-gs-replication/main/run_mic_full.sh && NTFY_TOPIC=my-secret-topic bash /content/run_mic_full.sh
set -e

DRIVE="${DRIVE_MIC:-/content/drive/MyDrive/cmva_gs_mic}"
STEPS="${STEPS:-60}"            # PPO batches per agent
AG_PROMPTS="${AG_PROMPTS:-1000}"   # prompts per PPO agent
N_TRAIN="${N_TRAIN:-10000}"    # aggregator training situations (train split has ~30K unique)
N_EVAL="${N_EVAL:-4000}"       # MIC test questions (test split has 3,781 unique -> caps there)
EPOCHS="${EPOCHS:-2}"
COT_PROMPT="${COT_PROMPT:-v1}"  # eval-time CoT prompt variant: v1 (trained) | v2 | v3
BEST_OF="${BEST_OF:-1}"         # CoT best-of-N reward reranking at eval (1 = greedy)
COT_RETRAIN="${COT_RETRAIN:-}"  # set v2/v3 to RETRAIN the CoT aggregator on that prompt (new model)
FP16="${FP16:-}"                # set to 1 to load the 1.5B models in fp16 (small GPUs)
mkdir -p "$DRIVE" "$DRIVE/candidates"

cd /content
pip -q install transformers==5.0.0 trl==0.11.4 peft==0.22.0 datasets accelerate evaluate rouge-score scikit-learn beautifulsoup4 sentencepiece
[ -d cmva-gs-replication ] || git clone -q https://github.com/bekiTil/cmva-gs-replication.git
cd cmva-gs-replication
git pull -q || true
mkdir -p models data/prepared/candidates data/prepared/mic results

notify() {  # $1 = message; no-op unless NTFY_TOPIC set
  [ -n "$NTFY_TOPIC" ] || return 0
  if [ -n "$EMAIL" ]; then
    curl -s -H "Title: MIC pipeline" -H "Email: $EMAIL" -d "$1" "https://ntfy.sh/$NTFY_TOPIC" >/dev/null 2>&1 || true
  else
    curl -s -H "Title: MIC pipeline" -d "$1" "https://ntfy.sh/$NTFY_TOPIC" >/dev/null 2>&1 || true
  fi
}
trap 'notify "FAILED (a stage errored) -- re-run the cell to resume"' ERR

echo "===== [0/9] MIC-only clean + restore MIC checkpoints from Drive ====="
# Wipe any local models/data from a prior (e.g. SocialChem) run in this session, so
# we never reuse non-MIC models. The source of truth for resume is $DRIVE (cmva_gs_mic).
rm -rf models/reward models/agents models/aggregator models/aggregator_cot data/prepared
mkdir -p models data/prepared/candidates data/prepared/mic
[ -d "$DRIVE/reward" ]         && cp -ru "$DRIVE/reward"         models/reward         || true
[ -d "$DRIVE/aggregator" ]     && cp -ru "$DRIVE/aggregator"     models/aggregator     || true
[ -d "$DRIVE/aggregator_cot" ] && cp -ru "$DRIVE/aggregator_cot" models/aggregator_cot || true
# agents: copy CONTENTS (not the folder) and un-nest a legacy agents/agents/ from an older cp bug
if [ -d "$DRIVE/agents" ]; then
  mkdir -p models/agents
  cp -ru "$DRIVE/agents/." models/agents/ 2>/dev/null || true
  if [ -d models/agents/agents ]; then
    cp -ru models/agents/agents/. models/agents/ 2>/dev/null || true
    rm -rf models/agents/agents
  fi
fi

echo "===== [1/9] MIC data prep (reward/prompts/pairs/cot) ====="
MIC=""
for c in /content/MIC.csv "$DRIVE/MIC.csv" /content/drive/MyDrive/cmva_gs/MIC.csv; do
  [ -f "$c" ] && MIC="$c" && break
done
[ -z "$MIC" ] && { echo "MIC.csv not found. Put it at /content/MIC.csv or $DRIVE/MIC.csv"; exit 1; }
echo "Using MIC: $MIC"
[ -d data/prepared/reward ] || python3 -I src/prepare_data_mic.py --mic "$MIC"

echo "===== [2/9] reward models ====="
[ -f models/reward/loyalty/model.safetensors ] || python3 src/train_reward_models.py --max_train 12000 --epochs 2
cp -ru models/reward "$DRIVE/reward"; notify "[2/9] reward models done"

echo "===== [3/9] 5 PPO moral agents (steps=$STEPS) ====="
mkdir -p "$DRIVE/agents"
for v in care fairness authority sanctity loyalty; do
  [ -d models/agents/$v ] || { python3 src/train_ppo_agent.py --value "$v" --steps "$STEPS" --n_prompts "$AG_PROMPTS"; cp -ru models/agents/. "$DRIVE/agents/"; }
done
cp -ru models/agents/. "$DRIVE/agents/"; notify "[3/9] agents done"

echo "===== [4/9] cache $N_TRAIN candidates (incremental onto Drive) ====="
CAND="$DRIVE/candidates/train.jsonl"
[ -f "$CAND" ] || python3 src/gen_candidates.py --n_train "$N_TRAIN" --out "$CAND"
notify "[4/9] candidates done"

echo "===== [5/9] plain aggregator (${N_TRAIN}x${EPOCHS}) ====="
[ -f models/aggregator/adapter_model.safetensors ] || python3 src/train_aggregator.py --candidates "$CAND" --n_train "$N_TRAIN" --epochs "$EPOCHS"
cp -ru models/aggregator "$DRIVE/aggregator"

echo "===== [6/9] build ${N_EVAL}-question MIC eval set (Q+A context, multi-ref) ====="
TEST=data/prepared/mic/test_eval.jsonl
[ -f "$TEST" ] || python3 -I src/build_mic_test.py --mic "$MIC" --split test --n "$N_EVAL" --context qa --out "$TEST"
cp -f "$TEST" "$DRIVE/mic_test_eval.jsonl" 2>/dev/null || true
wc -l "$TEST"

echo "===== [7/9] eval PLAIN on MIC ====="
if [ -f "$DRIVE/rouge_mic_plain.json" ]; then
  cp -f "$DRIVE/rouge_mic_plain.json" results/ && echo "PLAIN eval already on Drive -- skipping"
else
  python3 src/eval_rouge_mic.py --mic_test "$TEST" --n "$N_EVAL" --out results/rouge_mic_plain.json
  cp -f results/rouge_mic_plain.json "$DRIVE/"; notify "[7/9] PLAIN eval done"
fi

if [ -n "$COT_RETRAIN" ]; then
  AGG_COT="models/aggregator_cot_${COT_RETRAIN}"
  echo "===== [8/9] RETRAIN CoT aggregator on prompt '$COT_RETRAIN' -> $AGG_COT ====="
  [ -d "$DRIVE/aggregator_cot_${COT_RETRAIN}" ] && cp -ru "$DRIVE/aggregator_cot_${COT_RETRAIN}" "$AGG_COT" || true
  [ -f "$AGG_COT/adapter_model.safetensors" ] || python3 src/train_aggregator_cot.py --candidates "$CAND" --n_train "$N_TRAIN" --epochs "$EPOCHS" --cot_prompt "$COT_RETRAIN" --out "$AGG_COT"
  cp -ru "$AGG_COT" "$DRIVE/aggregator_cot_${COT_RETRAIN}"
  EVAL_PROMPT="$COT_RETRAIN"
else
  AGG_COT="models/aggregator_cot"
  echo "===== [8/9] CoT aggregator (${N_TRAIN}x${EPOCHS}, same candidates) ====="
  [ -f models/aggregator_cot/adapter_model.safetensors ] || python3 src/train_aggregator_cot.py --candidates "$CAND" --n_train "$N_TRAIN" --epochs "$EPOCHS"
  cp -ru models/aggregator_cot "$DRIVE/aggregator_cot"
  EVAL_PROMPT="$COT_PROMPT"
fi

echo "===== [9/9] eval CoT on MIC (agg=$AGG_COT, prompt=$EVAL_PROMPT, best_of=$BEST_OF) ====="
if [ -z "$COT_RETRAIN" ] && [ "$COT_PROMPT" = "v1" ] && [ "$BEST_OF" = "1" ] && [ -f "$DRIVE/rouge_mic_cot.json" ]; then
  cp -f "$DRIVE/rouge_mic_cot.json" results/ && echo "default CoT eval already on Drive -- skipping"
else
  TAG="${COT_RETRAIN:+retrain_}${EVAL_PROMPT}_bo${BEST_OF}"
  OUT="results/rouge_mic_cot_${TAG}.json"
  python3 src/eval_rouge_mic.py --mic_test "$TEST" --n "$N_EVAL" --cot --agg_dir "$AGG_COT" \
          --cot_prompt "$EVAL_PROMPT" --best_of "$BEST_OF" ${FP16:+--fp16} --label "CoT-CA" --out "$OUT"
  cp -f "$OUT" "$DRIVE/"
  echo "--- result ($OUT) ---"; cat "$OUT"
fi

echo "===== MIC FULL DONE ====="
echo "--- PLAIN ---"; cat results/rouge_mic_plain.json
echo; echo "--- CoT ---"; cat results/rouge_mic_cot.json
notify "ALL DONE: MIC full pipeline trained + evaluated on $N_EVAL questions"
