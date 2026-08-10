#!/usr/bin/env python3
"""
Computes SentencePiece-tokenized ROUGE-L for extractive-only,
abstractive-only, and hybrid summaries against the gold reference

Usage:
    python src/evaluation/evaluate_rouge.py \
        --generated_file results/generated_summaries.csv \
        --output_file results/rouge_scores.csv \
          
"""
import argparse

import pandas as pd
from rouge_score import rouge_scorer
from transformers import AutoTokenizer
from tqdm import tqdm

METHOD_COLUMNS = {
    "extractive": "extractive_summary",
    "abstractive": "abstractive_summary",
    "hybrid": "hybrid_summary",
}


class SPTokenizer:
    def __init__(self, hf_tokenizer):
        self.tok = hf_tokenizer

    def tokenize(self, text):
        return self.tok.tokenize(str(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generated_file", required=True,
                     help="CSV from src/summarization/generate_summaries.py")
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--reference_col", default="reference_summary")
    ap.add_argument("--tokenizer_name", default="google/mt5-small")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.generated_file)
    if args.limit is not None:
        df = df.head(args.limit).reset_index(drop=True)

    hf_tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False,
                                       tokenizer=SPTokenizer(hf_tokenizer))

    records = []
    for method, col in METHOD_COLUMNS.items():
        if col not in df.columns:
            print(f"Skipping '{method}': column '{col}' not found in {args.generated_file}")
            continue
        for i, row in tqdm(df.iterrows(), total=len(df), desc=method):
            score = scorer.score(str(row[args.reference_col]), str(row[col]))
            records.append({"id": row.get("id", i), "method": method,
                             "rougeL_f": score["rougeL"].fmeasure})

    out_df = pd.DataFrame(records)
    out_df.to_csv(args.output_file, index=False)
    print(f"Saved -> {args.output_file}")
    print(out_df.groupby("method")["rougeL_f"].mean())


if __name__ == "__main__":
    main()
