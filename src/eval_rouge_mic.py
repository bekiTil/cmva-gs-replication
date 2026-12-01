"""
ROUGE eval on the Moral Integrity Corpus (MIC) test set, the corpus the CMVA-GS
paper reports Figure 2 on. Unlike our SocialChem eval (one gold RoT per item),
each MIC question has several annotator RoTs, so we score each system output
against ALL of a question's references and take the max (multi-reference ROUGE,
the standard MIC protocol). We also print single-reference (first RoT) numbers so
the effect of multi-reference scoring is explicit.

Reads a file built by build_mic_test.py: {"situation":..., "targets":[rot,...]}.
Same generation pipeline as eval_rouge.py (PT base + 5 agents -> aggregator).

Usage (Colab, after restoring models):
  python3 src/eval_rouge_mic.py --mic_test data/prepared/mic/test100.jsonl --n 100
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import VALUES, PROFILES, build_prompt, generate_batch, get_device, extract_cot_answer, RewardScorer
from train_aggregator import build_agg_input, load_agent

METRICS = ["rouge1", "rouge2", "rougeL", "rougeLsum"]


def _cot_prompt_builder(variant):
    """Eval-time CoT instruction variants (no retraining). Keep the Situation/
    profile/candidate structure the LoRA was trained on; only the instruction line
    changes, nudging toward a short, reference-style final rule-of-thumb."""
    def build(situation, profile, candidates):
        prof = ", ".join(f"{v}={w:.1f}" for v, w in zip(VALUES, profile))
        cand = "\n".join(f"- ({v}) {c}" for v, c in zip(VALUES, candidates))
        if variant == "v2":
            instr = "In one sentence, reason about the main moral consequence, then give a short rule-of-thumb."
        elif variant == "v3":
            instr = ("Reason briefly, then write \"Aggregated answer:\" followed by a single short "
                     "rule-of-thumb on one line.")
        else:
            instr = "Reason about the consequences, then give the final answer."
        return (f"Situation: {situation}\nMoral profile: {prof}\n"
                f"Candidate answers:\n{cand}\n{instr}\n")
    return build


def rouge_multi(preds, refs_list, reduce="max"):
    """refs_list[i] is a list of reference strings for prediction i."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)
    agg = {k: 0.0 for k in METRICS}
    for p, refs in zip(preds, refs_list):
        per_metric = {k: [] for k in METRICS}
        for r in refs:
            s = scorer.score(r, p)
            for k in METRICS:
                per_metric[k].append(s[k].fmeasure)
        for k in METRICS:
            vals = per_metric[k] or [0.0]
            agg[k] += max(vals) if reduce == "max" else (sum(vals) / len(vals))
    return {k: v / len(preds) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic_test", default="data/prepared/mic/test100.jsonl")
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--gen_tokens", type=int, default=32)
    ap.add_argument("--agg_dir", default="models/aggregator")
    ap.add_argument("--cot", action="store_true")
    ap.add_argument("--cot_prompt", default="v1", choices=["v1", "v2", "v3"],
                    help="eval-time CoT instruction variant (no retraining): v1=trained default, "
                         "v2=concise one-sentence reason, v3=explicit short-RoT directive")
    ap.add_argument("--best_of", type=int, default=1,
                    help="CoT best-of-N: sample N answers per question, keep the one the 5 reward "
                         "models (profile-weighted) score highest. 1 = greedy (no reranking).")
    ap.add_argument("--fp16", action="store_true",
                    help="load the 1.5B models in float16 (needed on <8GB GPUs, e.g. RTX 2060 6GB)")
    ap.add_argument("--label", default="CMVA-GS")
    ap.add_argument("--out", default="results/rouge_mic.json")
    args = ap.parse_args()

    device = get_device()
    DT = torch.float16 if args.fp16 else torch.float32
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    items = [json.loads(l) for l in open(args.mic_test)][: args.n]
    refs_multi = [it["targets"] for it in items]
    refs_first = [[it["targets"][0]] for it in items]
    print(f"MIC test: {len(items)} questions, "
          f"{sum(len(r) for r in refs_multi)} total reference RoTs "
          f"(avg {sum(len(r) for r in refs_multi)/len(items):.2f}/question)")

    results = {}

    # --- PT base ---
    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=DT).to(device)
    base.eval()
    pt = generate_batch(base, tok, [build_prompt(it["situation"]) for it in items],
                        device, max_new_tokens=args.gen_tokens, bs=32, do_sample=False)
    results["PT-model"] = {"multi": rouge_multi(pt, refs_multi), "single": rouge_multi(pt, refs_first)}
    del base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- CMVA-GS: 5 agents -> aggregator ---
    if os.path.isdir(args.agg_dir):
        profile = PROFILES[args.profile]
        agent_prompts = [build_prompt(it["situation"]) for it in items]
        cand = {}
        for v in VALUES:
            agent = load_agent(args.base_model, v, tok, device, dtype=DT)
            cand[v] = generate_batch(agent, tok, agent_prompts, device,
                                     max_new_tokens=24, bs=32, do_sample=False)
            del agent
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        from peft import PeftModel
        agg_base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=DT).to(device)
        agg = PeftModel.from_pretrained(agg_base, args.agg_dir).to(device)
        agg.eval()
        if args.cot:
            cot_builder = _cot_prompt_builder(args.cot_prompt)
            agg_inputs = [cot_builder(it["situation"], profile, [cand[v][i] for v in VALUES])
                          for i, it in enumerate(items)]
            if args.best_of > 1:
                # best-of-N: sample N answers per question, keep the one the 5 reward
                # models (profile-weighted) score highest -- eval-time only, no retraining.
                scorers = {v: RewardScorer(v, device=device) for v in VALUES}
                wsum = sum(profile) or 1.0
                w = [p / wsum for p in profile]
                best_pred = ["(empty)"] * len(items)
                best_score = [-1.0] * len(items)
                for n in range(args.best_of):
                    raw = generate_batch(agg, tok, agg_inputs, device, max_new_tokens=96,
                                         bs=16, do_sample=True, first_line=False, max_len=320)
                    cands = [extract_cot_answer(t) for t in raw]
                    vscore = {v: scorers[v].score(cands) for v in VALUES}
                    for i in range(len(items)):
                        s = sum(w[j] * vscore[VALUES[j]][i] for j in range(len(VALUES)))
                        if s > best_score[i]:
                            best_score[i] = s
                            best_pred[i] = cands[i]
                    print(f"  best-of-{args.best_of}: sample {n + 1}/{args.best_of} scored")
                preds = best_pred
            else:
                raw = generate_batch(agg, tok, agg_inputs, device, max_new_tokens=96,
                                     bs=16, do_sample=False, first_line=False, max_len=320)
                preds = [extract_cot_answer(t) for t in raw]
        else:
            agg_inputs = [build_agg_input(it["situation"], profile, [cand[v][i] for v in VALUES])
                          for i, it in enumerate(items)]
            preds = generate_batch(agg, tok, agg_inputs, device, max_new_tokens=args.gen_tokens,
                                   bs=32, do_sample=False, max_len=320)
        results[args.label] = {"multi": rouge_multi(preds, refs_multi), "single": rouge_multi(preds, refs_first)}
    else:
        print(f"aggregator not found at {args.agg_dir}; skipping CMVA-GS row")

    os.makedirs("results", exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)

    for scheme in ["multi", "single"]:
        title = "multi-reference (max over ~3 RoTs, paper-style)" if scheme == "multi" else "single-reference (first RoT, our SocialChem style)"
        print(f"\n=== ROUGE on MIC test ({len(items)} Q) -- {title} ===")
        print(f"{'System':10s} " + " ".join(f"{m:>10s}" for m in METRICS))
        for name, r in results.items():
            print(f"{name:10s} " + " ".join(f"{r[scheme][m]*100:10.2f}" for m in METRICS))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
