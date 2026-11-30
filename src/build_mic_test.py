#!/usr/bin/env python3
"""Build a MIC (Moral Integrity Corpus) test set for ROUGE eval.

MIC.csv has one row per annotator Rule-of-Thumb; many rows share the same QA
(the Q/A context), each carrying a different human RoT. We group by QA so every
question gets the full set of reference RoTs (the paper scores against all of a
question's annotator RoTs, not a single gold answer like our SocialChem eval).

Output: one JSON object per line, {"situation": Q, "targets": [rot, ...], "moral": ...}
compatible with eval_rouge_mic.py (multi-reference ROUGE).

Usage:
  python3 -I src/build_mic_test.py --mic /path/to/MIC.csv --split test --n 100 --out data/prepared/mic/test100.jsonl
"""
import argparse, csv, json, os, sys

csv.field_size_limit(10_000_000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", required=True, help="path to MIC.csv")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--n", type=int, default=100, help="number of questions")
    ap.add_argument("--context", default="q", choices=["q", "qa"],
                    help="situation = question only ('q') or Q+A context ('qa', matches MIC training)")
    ap.add_argument("--out", default="data/prepared/mic/test100.jsonl")
    args = ap.parse_args()

    groups = {}        # QA -> dict(situation, targets, morals)
    order = []         # preserve first-seen order
    with open(args.mic, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (row.get("split") or "").strip() != args.split:
                continue
            qa = (row.get("QA") or "").strip()
            rot = (row.get("rot") or "").strip()
            q = (row.get("Q") or "").strip()
            a = (row.get("A") or "").strip()
            if not qa or not rot or not q:
                continue
            situation = qa if args.context == "qa" else q
            if not situation:
                continue
            g = groups.get(qa)
            if g is None:
                g = {"situation": situation, "targets": [], "moral": set()}
                groups[qa] = g
                order.append(qa)
            if rot not in g["targets"]:
                g["targets"].append(rot)
            m = (row.get("moral") or "").strip()
            if m:
                for part in m.split("|"):
                    g["moral"].add(part.strip())
            if len(order) >= args.n and qa not in groups:
                pass  # (won't happen; kept for clarity)
        # stop condition handled after loop by slicing

    picked = order[: args.n]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    nref = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for qa in picked:
            g = groups[qa]
            nref += len(g["targets"])
            f.write(json.dumps({
                "situation": g["situation"],
                "targets": g["targets"],
                "moral": sorted(g["moral"]),
            }) + "\n")
    avg = nref / max(1, len(picked))
    print(f"Wrote {len(picked)} questions to {args.out} "
          f"({nref} reference RoTs, avg {avg:.2f} per question)")


if __name__ == "__main__":
    main()
