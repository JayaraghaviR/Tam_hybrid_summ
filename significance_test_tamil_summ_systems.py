import argparse
import itertools
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel
from statsmodels.stats.multitest import multipletests
from transformers import AutoTokenizer
from rouge_score.rouge_scorer import RougeScorer


def sentencepiece_tokens(text, tokenizer):
    return tokenizer.tokenize(str(text))


def bootstrap_mean_difference(differences, iterations, seed):
    rng = np.random.default_rng(seed)
    values = np.asarray(differences, dtype=float)
    samples = rng.choice(values, size=(iterations, len(values)), replace=True)
    means = samples.mean(axis=1)
    return np.quantile(means, 0.025), np.quantile(means, 0.975)


def rank_biserial(differences):
    values = np.asarray(differences, dtype=float)
    nonzero = values[values != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = pd.Series(np.abs(nonzero)).rank(method="average").to_numpy()
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    denominator = positive + negative
    return float((positive - negative) / denominator) if denominator else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="significance_results.csv")
    parser.add_argument("--tokenizer", default="google/mt5-small")
    parser.add_argument("--reference-column", default="reference")
    parser.add_argument("--system1-column", default="system1")
    parser.add_argument("--system2-column", default="system2")
    parser.add_argument("--system3-column", default="system3")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    required = [
        args.reference_column,
        args.system1_column,
        args.system2_column,
        args.system3_column,
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = data.dropna(subset=required).copy()
    if len(data) < 2:
        raise ValueError("At least two paired document-level observations are required.")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=False)
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=lambda text: sentencepiece_tokens(text, tokenizer))

    systems = {
        "System 1": args.system1_column,
        "System 2": args.system2_column,
        "System 3": args.system3_column,
    }
    scores = {metric: {} for metric in ["rouge1", "rouge2", "rougeL"]}

    for system_name, column in systems.items():
        per_metric = {metric: [] for metric in scores}
        for reference, prediction in zip(data[args.reference_column], data[column]):
            result = scorer.score(str(reference), str(prediction))
            for metric in scores:
                per_metric[metric].append(result[metric].fmeasure)
        for metric in scores:
            scores[metric][system_name] = np.asarray(per_metric[metric], dtype=float)

    records = []
    for metric, metric_scores in scores.items():
        for system_a, system_b in itertools.combinations(systems.keys(), 2):
            a = metric_scores[system_a]
            b = metric_scores[system_b]
            differences = a - b
            if np.allclose(differences, 0):
                w_stat, w_p = 0.0, 1.0
            else:
                w_result = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="auto")
                w_stat, w_p = float(w_result.statistic), float(w_result.pvalue)

            t_result = ttest_rel(a, b, alternative="two-sided")
            sd_difference = differences.std(ddof=1)
            dz = float(differences.mean() / sd_difference) if sd_difference > 0 else 0.0
            ci_low, ci_high = bootstrap_mean_difference(differences, args.iterations, args.seed)

            records.append({
                "Metric": metric.upper(),
                "Comparison": f"{system_a} vs {system_b}",
                "N": len(differences),
                "Mean_System_A": a.mean(),
                "Mean_System_B": b.mean(),
                "Mean_Difference_A_minus_B": differences.mean(),
                "Wilcoxon_statistic": w_stat,
                "Wilcoxon_p": w_p,
                "Paired_t_statistic": float(t_result.statistic),
                "Paired_t_p": float(t_result.pvalue),
                "Cohens_dz": dz,
                "Wilcoxon_rank_biserial": rank_biserial(differences),
                "Bootstrap_95CI_lower": ci_low,
                "Bootstrap_95CI_upper": ci_high,
            })

    results = pd.DataFrame(records)
    results["Wilcoxon_p_Holm"] = multipletests(results["Wilcoxon_p"], method="holm")[1]
    results["Significant_Holm_0.05"] = results["Wilcoxon_p_Holm"] < 0.05
    results.to_csv(args.output, index=False, float_format="%.10g")
    print(results.to_string(index=False))
    print(f"\nSaved: {args.output}")
    print(f"Paired document count: {len(data)}")


if __name__ == "__main__":
    main()
