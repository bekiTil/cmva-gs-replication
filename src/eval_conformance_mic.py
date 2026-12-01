"""
Value-CONFORMANCE on the MIC test set -- the metric that measures moral alignment
(not lexical overlap like ROUGE). For each system's generated rule-of-thumb we ask
the 5 reward models: does this answer follow the question's moral value? Reported as
the mean P(conforms) over each question's annotated moral foundation(s).

Scores base (PT) + plain CMVA-GS + CoT-CA in ONE run, on the same MIC questions.
Each test item carries "moral" (its foundations), written by build_mic_test.py.

  python3 src/eval_conformance_mic.py --mic_test data/prepared/mic/test_eval.jsonl --n 4000 \
          --agg_dir models/aggregator --agg_cot_dir models/aggregator_cot
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (VALUES, PROFILES, build_prompt, generate_batch, get_device,
                    extract_cot_answer, RewardScorer)
from train_aggregator import build_agg_input, load_agent
from train_aggregator_cot import build_agg_input_cot


def conformance(preds, items, by_value_cache=None, scorers=None):
    """Mean over questions of P(answer conforms to the question's moral value).
    Each pred is scored by every value's reward model (cheap); per item we average
    over that item's annotated foundations (fallback: all 5)."""
    by_value = {v: scorers[v].score(preds) for v in VALUES}
    per_item = []
    for i, it in enumerate(items):
        vals = [v for v in it.get("moral", []) if v in VALUES] or VALUES
        per_item.append(sum(by_value[v][i] for v in vals) / len(vals))
    return sum(per_item) / len(per_item)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic_test", default="data/prepared/mic/test_eval.jsonl")
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--gen_tokens", type=int, default=32)
    ap.add_argument("--agg_dir", default="models/aggregator")
    ap.add_argument("--agg_cot_dir", default="models/aggregator_cot")
    ap.add_argument("--cot_prompt", default="v1", choices=["v1", "v2", "v3"])
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--out", default="results/conformance_mic.json")
    args = ap.parse_args()

    device = get_device()
    DT = torch.float16 if args.fp16 else torch.float32
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    profile = PROFILES[args.profile]

    items = [json.loads(l) for l in open(args.mic_test)][: args.n]
    print(f"MIC test: {len(items)} questions")
    scorers = {v: RewardScorer(v, device=device) for v in VALUES}
    results = {}

    # --- PT base ---
    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=DT).to(device)
    base.eval()
    pt = generate_batch(base, tok, [build_prompt(it["situation"]) for it in items],
                        device, max_new_tokens=args.gen_tokens, bs=32, do_sample=False)
    results["PT-model"] = conformance(pt, items, scorers=scorers)
    del base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- 5 agents -> candidates (shared) ---
    agent_prompts = [build_prompt(it["situation"]) for it in items]
    cand = {}
    for v in VALUES:
        agent = load_agent(args.base_model, v, tok, device, dtype=DT)
        cand[v] = generate_batch(agent, tok, agent_prompts, device, max_new_tokens=24, bs=32, do_sample=False)
        del agent
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    from peft import PeftModel

    # --- plain aggregator ---
    if os.path.isdir(args.agg_dir):
        b = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=DT).to(device)
        agg = PeftModel.from_pretrained(b, args.agg_dir).to(device); agg.eval()
        inp = [build_agg_input(it["situation"], profile, [cand[v][i] for v in VALUES]) for i, it in enumerate(items)]
        plain = generate_batch(agg, tok, inp, device, max_new_tokens=args.gen_tokens, bs=32, do_sample=False, max_len=320)
        results["CMVA-GS(plain)"] = conformance(plain, items, scorers=scorers)
        del agg, b
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- CoT aggregator ---
    if os.path.isdir(args.agg_cot_dir):
        b = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=DT).to(device)
        agg = PeftModel.from_pretrained(b, args.agg_cot_dir).to(device); agg.eval()
        inp = [build_agg_input_cot(it["situation"], profile, [cand[v][i] for v in VALUES], args.cot_prompt)
               for i, it in enumerate(items)]
        raw = generate_batch(agg, tok, inp, device, max_new_tokens=96, bs=16, do_sample=False, first_line=False, max_len=320)
        cotp = [extract_cot_answer(t) for t in raw]
        results["CoT-CA"] = conformance(cotp, items, scorers=scorers)
        del agg, b

    os.makedirs("results", exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print("\n=== Value-conformance on MIC test (mean P(answer follows its moral value)) ===")
    for name, s in results.items():
        print(f"{name:16s} {s*100:6.2f}%")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
