#!/usr/bin/env python3
"""
Downloads the Tamil subset of XL-Sum (Hasan et al., 2021) from the Hugging
Face Hub and writes normalized JSONL splits used by the rest of the pipeline.

XL-Sum: https://github.com/csebuetnlp/xlsum
HF dataset id: csebuetnlp/xlsum, config "tamil"

Output columns per row: id, url, title, text (source article), summary (gold).

Usage:
    python src/data/prepare_xlsum_tamil.py --out_dir data/
"""
import argparse
import json
import os

from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--dataset_name", default="csebuetnlp/xlsum")
    ap.add_argument("--config_name", default="tamil")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ds = load_dataset(args.dataset_name, args.config_name)

    for split, hf_split in [("train", "train"), ("validation", "validation"), ("test", "test")]:
        out_path = os.path.join(args.out_dir, f"xlsum_tamil_{split}.jsonl")
        n = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for row in ds[hf_split]:
                rec = {
                    "id": row.get("id", n),
                    "url": row.get("url", ""),
                    "title": row.get("title", ""),
                    "text": row["text"],
                    "summary": row["summary"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        print(f"[{split}] wrote {n} rows -> {out_path}")


if __name__ == "__main__":
    main()
