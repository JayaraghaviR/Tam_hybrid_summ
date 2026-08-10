#!/usr/bin/env bash
# Smoke test: runs the ENTIRE pipeline end-to-end on tiny subsets so it
# completes in a few minutes on CPU. Use this to validate the pipeline
# before committing to a full GPU run via run_full_pipeline.sh.
set -euo pipefail

DATA_DIR="data"
CKPT_DIR="checkpoints_quicktest"
RESULTS_DIR="results_quicktest"
N=20

mkdir -p "$DATA_DIR" "$CKPT_DIR" "$RESULTS_DIR"

echo "== 1/9: preparing Tamil XL-Sum =="
python src/data/prepare_xlsum_tamil.py --out_dir "$DATA_DIR"

echo "== 2/9: preparing Tamil IndicXNLI =="
python src/data/prepare_indicxnli_tamil.py --out_dir "$DATA_DIR"

echo "== 3/9: training Tamil NLI model (tiny subset, 1 epoch) =="
python src/nli/train_indicbert_nli.py \
    --config configs/nli.yaml \
    --train_file "$DATA_DIR/indicxnli_tamil_train.jsonl" \
    --validation_file "$DATA_DIR/indicxnli_tamil_validation.jsonl" \
    --output_dir "$CKPT_DIR/nli" \
    --limit_train "$N" --limit_eval "$N"

echo "== 4/9: training mT5-small HYBRID (tiny subset, 1 epoch) =="
python src/summarization/train_mt5.py \
    --config configs/mt5_hybrid.yaml \
    --train_file "$DATA_DIR/xlsum_tamil_train.jsonl" \
    --validation_file "$DATA_DIR/xlsum_tamil_validation.jsonl" \
    --output_dir "$CKPT_DIR/mt5_hybrid" \
    --limit_train "$N" --limit_eval "$N"

echo "== 5/9: training mT5-small ABSTRACTIVE-ONLY (tiny subset, 1 epoch) =="
python src/summarization/train_mt5.py \
    --config configs/mt5_abstractive.yaml \
    --train_file "$DATA_DIR/xlsum_tamil_train.jsonl" \
    --validation_file "$DATA_DIR/xlsum_tamil_validation.jsonl" \
    --output_dir "$CKPT_DIR/mt5_abstractive" \
    --limit_train "$N" --limit_eval "$N"

echo "== 6/9: generating summaries (first $N test rows) =="
python src/summarization/generate_summaries.py \
    --train_file "$DATA_DIR/xlsum_tamil_train.jsonl" \
    --test_file "$DATA_DIR/xlsum_tamil_test.jsonl" \
    --abstractive_model_dir "$CKPT_DIR/mt5_abstractive" \
    --hybrid_model_dir "$CKPT_DIR/mt5_hybrid" \
    --output_file "$RESULTS_DIR/generated_summaries.csv" \
    --limit "$N"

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

echo "Quick test done. See $RESULTS_DIR/ (models are NOT publication-quality — 1 epoch, $N rows)."
