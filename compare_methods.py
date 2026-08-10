#!/usr/bin/env python3
"""

Usage:
    python src/evaluation/compare_methods.py \
        --rouge_file results/rouge_scores.csv \
        --nli_file results/nli_scores.csv \
        --output_table results/comparison_table.csv \
        --output_figure results/comparison_figure5.png
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd

METHOD_ORDER = ["abstractive", "extractive", "hybrid"]
METHOD_DISPLAY = {
    "abstractive": "Abstractive Only",
    "extractive": "Extractive Only",
    "hybrid": "Hybrid (Proposed)",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rouge_file", required=True)
    ap.add_argument("--nli_file", required=True)
    ap.add_argument("--output_table", required=True)
    ap.add_argument("--output_figure", required=True)
    args = ap.parse_args()

    rouge_df = pd.read_csv(args.rouge_file)
    nli_df = pd.read_csv(args.nli_file)

    rouge_mean = rouge_df.groupby("method")["rougeL_f"].mean()
    nli_mean = nli_df.groupby("method")["nli_entailment"].mean()

    methods = [m for m in METHOD_ORDER if m in rouge_mean.index or m in nli_mean.index]
    table = pd.DataFrame({
        "Method on the test set": [METHOD_DISPLAY[m] for m in methods],
        "Average ROUGE-L": [round(float(rouge_mean.get(m, float("nan"))), 4) for m in methods],
        "Average NLI (entailment) Score": [round(float(nli_mean.get(m, float("nan"))), 4) for m in methods],
    })
    table.to_csv(args.output_table, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved table -> {args.output_table}")

    # Figure-5 style grouped horizontal bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    y = range(len(methods))
    bar_h = 0.35
    ax.barh([i + bar_h / 2 for i in y], [rouge_mean.get(m, 0) for m in methods],
            height=bar_h, label="ROUGE-L", color="#1F6FEB")
    ax.barh([i - bar_h / 2 for i in y], [nli_mean.get(m, 0) for m in methods],
            height=bar_h, label="Entailment Score", color="#D1453B")
    ax.set_yticks(list(y))
    ax.set_yticklabels([METHOD_DISPLAY[m] for m in methods])
    ax.set_xlabel("Score")
    ax.set_xlim(0, 1.0)
    ax.set_title("NLI and ROUGE-L score comparison")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(args.output_figure, dpi=200)
    print(f"Saved figure -> {args.output_figure}")


if __name__ == "__main__":
    main()
