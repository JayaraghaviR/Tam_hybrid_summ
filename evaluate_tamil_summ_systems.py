import argparse
from pathlib import Path

import pandas as pd
from rouge_score.rouge_scorer import RougeScorer
from transformers import AutoTokenizer


def sentencepiece_tokens(text, tokenizer):
    return tokenizer.tokenize(str(text))


def rouge_l(reference, prediction, scorer):
    return scorer.score(str(reference), str(prediction))["rougeL"].fmeasure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="system_comparison.csv")
    parser.add_argument("--tokenizer", default="google/mt5-small")
    parser.add_argument("--id-column", default="doc_id")
    parser.add_argument("--reference-column", default="reference")
    parser.add_argument("--system1-column", default="system1")
    parser.add_argument("--system2-column", default="system2")
    parser.add_argument("--system3-column", default="system3")
    parser.add_argument("--system1-nli-column", default="system1_nli")
    parser.add_argument("--system2-nli-column", default="system2_nli")
    parser.add_argument("--system3-nli-column", default="system3_nli")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    required = [
        args.reference_column,
        args.system1_column,
        args.system2_column,
        args.system3_column,
        args.system1_nli_column,
        args.system2_nli_column,
        args.system3_nli_column,
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = data.dropna(subset=required).copy()
    if data.empty:
        raise ValueError("No complete document-level rows found.")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=False)
    scorer = RougeScorer(["rougeL"], tokenizer=lambda text: sentencepiece_tokens(text, tokenizer))

    systems = [
        ("System 1", args.system1_column, args.system1_nli_column),
        ("System 2", args.system2_column, args.system2_nli_column),
        ("System 3", args.system3_column, args.system3_nli_column),
    ]

    rows = []
    for name, prediction_column, nli_column in systems:
        rouge_values = [
            rouge_l(reference, prediction, scorer)
            for reference, prediction in zip(data[args.reference_column], data[prediction_column])
        ]
        nli_values = pd.to_numeric(data[nli_column], errors="coerce").dropna()
        approaches = {
            "System 1": "Abstractive",
            "System 2": "Factuality-aware abstractive",
            "System 3": "Hybrid input (TF-IDF extractive + abstractive)",
        }
        rows.append({
            "System": name,
            "Summarization approach": approaches[name],
            "Backbone model": "mT5-small",
            "ROUGE-L": sum(rouge_values) / len(rouge_values),
            "NLI": nli_values.mean(),
            "ROUGE-L SD": pd.Series(rouge_values).std(ddof=1),
            "NLI SD": nli_values.std(ddof=1),
            "ROUGE-L corpus aggregate": scorer.score(
                " ".join(data[args.reference_column].astype(str)),
                " ".join(data[prediction_column].astype(str))
            )["rougeL"].fmeasure,
            "N documents": len(rouge_values),
        })

    result = pd.DataFrame(rows)
    result.to_csv(args.output, index=False, float_format="%.6f")
    print(result.to_string(index=False))
    print(f"\nSaved: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
