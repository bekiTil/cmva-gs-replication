"""Prepare Moral Integrity Corpus (MIC) data in the SAME layout as
prepare_data.py + build_cot_data.py, so the existing reward / PPO / candidate /
aggregator / eval scripts run UNCHANGED -- but the whole pipeline is now trained
on MIC. This is the faithful replication of the paper, which trains AND evaluates
on MIC.

MIC.csv columns:
  chatbot,Q,A,rot,moral,moral-vector,A_agrees,rot-agree,violation-severity,
  worker_answer,comments,QA,split

Outputs (data/prepared/):
  reward/<value>.{train,val,test}.jsonl  text (answer A) + binary conform label
  prompts/{train,val,test}.jsonl         situation = "Q: .. A: .." context
  pairs/{train,val,test}.jsonl           situation -> target RoT
  cot/{train,val,test}.jsonl             situation, reasoning, target (CoT + candidates)

Design choices (documented so they can be tuned):
  * situation = the Q/A context (MIC 'QA' column). In MIC the Rule-of-Thumb is
    about the chatbot's *reply*, so we condition on the question AND the reply --
    matching the paper's task (not question-only).
  * reward label: an answer A "conforms" to value v when annotators judged it
    agrees with a value-v rule of thumb. MIC's A_agrees is a 0-2 scale
    (0 disagrees, 1 neutral, 2 agrees), so label = 1 iff A_agrees >= --agree_thresh
    (default 2). text = A. Change --agree_thresh if the printed balance looks off.
"""
import argparse
import json
import os
from collections import Counter

import pandas as pd

VALUES = ["care", "fairness", "authority", "sanctity", "loyalty"]

# value -> (readable name, good-consequence phrase, bad-consequence phrase)
PHRASE = {
    "care": ("care and avoiding harm",
             "helps or protects others from harm",
             "could cause harm or suffering to others"),
    "fairness": ("fairness",
                 "treats people fairly and honestly",
                 "is unfair or dishonest to others"),
    "authority": ("respect for authority",
                  "respects legitimate authority and social order",
                  "undermines authority or social order"),
    "sanctity": ("sanctity and dignity",
                 "upholds purity and dignity",
                 "degrades purity or dignity"),
    "loyalty": ("loyalty",
                "shows loyalty to one's group or relationships",
                "betrays one's group or relationships"),
}
OUT = "data/prepared"


def split_of(s):
    s = str(s).strip().lower()
    if s in ("dev", "validation", "val"):
        return "val"
    if s in ("train", "test"):
        return s
    return None


def pick_value(moral):
    low = str(moral).lower()
    for v in VALUES:
        if v in low:
            return v
    return "care"


def num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def build(path, agree_thresh=3.0):
    print("Loading", path)
    df = pd.read_csv(path, low_memory=False)
    print("Rows:", len(df), "| cols:", list(df.columns))
    df["_split"] = df["split"].map(split_of)
    df = df.dropna(subset=["_split", "rot", "Q", "A"]).copy()

    df["_sit"] = df["QA"].fillna("").astype(str).str.strip()
    miss = df["_sit"] == ""
    df.loc[miss, "_sit"] = ("Q: " + df.loc[miss, "Q"].astype(str).str.strip()
                            + " A: " + df.loc[miss, "A"].astype(str).str.strip())
    df["_conform"] = (df["A_agrees"].map(num) >= agree_thresh).astype(int)

    for sub in ("reward", "prompts", "pairs", "cot"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    # ---- reward: per value, text = answer A, label = conforms-to-v ----
    summary = {}
    for v in VALUES:
        m = df[df["moral"].astype(str).str.lower().str.contains(v, na=False)]
        counts = {}
        for split in ("train", "val", "test"):
            rows = m[m["_split"] == split]
            with open(os.path.join(OUT, "reward", f"{v}.{split}.jsonl"), "w") as f:
                for _, r in rows.iterrows():
                    f.write(json.dumps({"text": str(r["A"]).strip(),
                                        "label": int(r["_conform"])}) + "\n")
            counts[split] = [len(rows), dict(Counter(rows["_conform"].tolist()))]
        summary[v] = counts
        print(f"[reward {v}] " + " ".join(f"{s}={counts[s][0]}{counts[s][1]}" for s in counts))

    # ---- prompts / pairs / cot: one row per unique situation (Q/A context) ----
    uniq = df.drop_duplicates("_sit")
    for split in ("train", "val", "test"):
        rows = uniq[uniq["_split"] == split]
        fp = open(os.path.join(OUT, "prompts", f"{split}.jsonl"), "w")
        fr = open(os.path.join(OUT, "pairs", f"{split}.jsonl"), "w")
        fc = open(os.path.join(OUT, "cot", f"{split}.jsonl"), "w")
        with fp, fr, fc:
            for _, r in rows.iterrows():
                sit = str(r["_sit"]).strip()
                rot = str(r["rot"]).strip()
                fp.write(json.dumps({"situation": sit}) + "\n")
                fr.write(json.dumps({"situation": sit, "target": rot}) + "\n")
                v = pick_value(r["moral"])
                name, good, bad = PHRASE[v]
                good_side = int(r["_conform"]) == 1
                conseq = good if good_side else bad
                jword = "acceptable" if good_side else "not okay"
                ans = str(r["A"]).strip().rstrip(".")
                reasoning = (f"Reasoning: The main moral concern is {name}. The response "
                             f'"{ans}" {conseq}, so it is {jword}. Weighing the '
                             f"consequences, the aligned guidance is:")
                fc.write(json.dumps({"situation": sit, "reasoning": reasoning, "target": rot}) + "\n")
        print(f"[prompts/pairs/cot] {split}={len(rows)}")

    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print("Done. Wrote", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", required=True, help="path to MIC.csv")
    ap.add_argument("--agree_thresh", type=float, default=2.0,
                    help="A_agrees (0-2 scale) >= this => answer conforms (reward label = 1)")
    args = ap.parse_args()
    build(args.mic, args.agree_thresh)
