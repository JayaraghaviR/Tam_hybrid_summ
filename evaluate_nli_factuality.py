#!/usr/bin/env python3
"""
Computes the NLI entailment factuality score 
"""
import argparse
import os
import sys

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.nli.nli_scorer import TamilNLIScorer  # noqa: E402

METHOD_COLUMNS = {
    "extractive": "extractive_summary",
    "abstractive": "abstractive_summary",
    "hybrid": "hybrid_summary",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generated_file", required=True,
                     help="CSV from src/summarization/generate_summaries.py")
    ap.add_argument("--nli_model_dir", required=True,
                     help="Output dir from src/nli/train_indicbert_nli.py")
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--source_col", default="text")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.generated_file)
    if args.limit is not None:
        df = df.head(args.limit).reset_index(drop=True)

    scorer = TamilNLIScorer(args.nli_model_dir)

    records = []
    for method, col in METHOD_COLUMNS.items():
        if col not in df.columns:
            print(f"Skipping '{method}': column '{col}' not found in {args.generated_file}")
            continue
        for i, row in tqdm(df.iterrows(), total=len(df), desc=method):
            score = scorer.score_summary(str(row[args.source_col]), str(row[col]))
            records.append({"id": row.get("id", i), "method": method, "nli_entailment": score})

    out_df = pd.DataFrame(records)
    out_df.to_csv(args.output_file, index=False)
    print(f"Saved -> {args.output_file}")
    print(out_df.groupby("method")["nli_entailment"].mean())


if __name__ == "__main__":
    main()
