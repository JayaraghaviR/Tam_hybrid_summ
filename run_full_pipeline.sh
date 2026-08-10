#!/usr/bin/env bash
# End-to-end pipeline on the FULL dataset. Requires a CUDA GPU for
# reasonable runtime (paper: ~6.5h for mT5-small on an RTX 2080 Ti).
set -euo pipefail

DATA_DIR="data"
CKPT_DIR="checkpoints"
RESULTS_DIR="results"

mkdir -p "$DATA_DIR" "$CKPT_DIR" "$RESULTS_DIR"

echo "== 1/9: preparing Tamil XL-Sum =="
python src/data/prepare_xlsum_tamil.py --out_dir "$DATA_DIR"

echo "== 2/9: preparing Tamil IndicXNLI =="
python src/data/prepare_indicxnli_tamil.py --out_dir "$DATA_DIR"

echo "== 3/9: training Tamil NLI model (IndicBERT on IndicXNLI-ta) =="
python src/nli/train_indicbert_nli.py \
    --config configs/nli.yaml \
    --train_file "$DATA_DIR/indicxnli_tamil_train.jsonl" \
    --validation_file "$DATA_DIR/indicxnli_tamil_validation.jsonl" \
    --output_dir "$CKPT_DIR/nli"

echo "== 4/9: training mT5-small HYBRID (TF-IDF + article) =="
python src/summarization/train_mt5.py \
    --config configs/mt5_hybrid.yaml \
    --train_file "$DATA_DIR/xlsum_tamil_train.jsonl" \
    --validation_file "$DATA_DIR/xlsum_tamil_validation.jsonl" \
    --output_dir "$CKPT_DIR/mt5_hybrid"

echo "== 5/9: training mT5-small ABSTRACTIVE-ONLY baseline =="
python src/summarization/train_mt5.py \
    --config configs/mt5_abstractive.yaml \
    --train_file "$DATA_DIR/xlsum_tamil_train.jsonl" \
    --validation_file "$DATA_DIR/xlsum_tamil_validation.jsonl" \
    --output_dir "$CKPT_DIR/mt5_abstractive"

echo "== 6/9: generating extractive / abstractive / hybrid summaries on test set =="
python src/summarization/generate_summaries.py \
    --train_file "$DATA_DIR/xlsum_tamil_train.jsonl" \
    --test_file "$DATA_DIR/xlsum_tamil_test.jsonl" \
    --abstractive_model_dir "$CKPT_DIR/mt5_abstractive" \
    --hybrid_model_dir "$CKPT_DIR/mt5_hybrid" \
    --output_file "$RESULTS_DIR/generated_summaries.csv"

echo "== 7/9: ROUGE-L evaluation =="
python src/evaluation/evaluate_rouge.py \
    --generated_file "$RESULTS_DIR/generated_summaries.csv" \
    --output_file "$RESULTS_DIR/rouge_scores.csv"

echo "== 8/9: NLI factuality evaluation =="
python src/evaluation/evaluate_nli_factuality.py \
    --generated_file "$RESULTS_DIR/generated_summaries.csv" \
    --nli_model_dir "$CKPT_DIR/nli" \
    --output_file "$RESULTS_DIR/nli_scores.csv"

echo "== 9/9: comparison table + figure =="
python src/evaluation/compare_methods.py \
    --rouge_file "$RESULTS_DIR/rouge_scores.csv" \
    --nli_file "$RESULTS_DIR/nli_scores.csv" \
    --output_table "$RESULTS_DIR/comparison_table.csv" \
    --output_figure "$RESULTS_DIR/comparison_figure5.png"

echo "Done. See $RESULTS_DIR/"
