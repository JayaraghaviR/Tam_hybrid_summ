#!/usr/bin/env python3
"""
Downloads the Tamil configuration of IndicXNLI (Aggarwal et al., EMNLP 2022)
from the Hugging Face Hub and writes normalized JSONL splits used to train
the Tamil NLI factuality model.

HF dataset id: Divyanshu/indicxnli, config "ta"
Label mapping (matches the paper and the source dataset):
    0 = entailment, 1 = neutral, 2 = contradiction

Usage:
    python src/data/prepare_indicxnli_tamil.py --out_dir data/
"""
import argparse
import json
import os

from datasets import load_dataset

LABEL_NAMES = {0: "entailment", 1: "neutral", 2: "contradiction"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--dataset_name", default="Divyanshu/indicxnli")
    ap.add_argument("--config_name", default="ta")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ds = load_dataset(args.dataset_name, args.config_name)

    for split, hf_split in [("train", "train"), ("validation", "validation"), ("test", "test")]:
        out_path = os.path.join(args.out_dir, f"indicxnli_tamil_{split}.jsonl")
        n = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for row in ds[hf_split]:
                label = int(row["label"])
                rec = {
                    "premise": row["premise"],
                    "hypothesis": row["hypothesis"],
                    "label": label,
                    "label_name": LABEL_NAMES.get(label, "unknown"),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        print(f"[{split}] wrote {n} rows -> {out_path}")


if __name__ == "__main__":
    main()
