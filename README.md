# Factuality-Aware Tamil Summarization with NLI Evaluation and Hybrid Summarization

Reference implementation accompanying the paper *"Factuality-Aware Tamil Summarization
with Natural Language Inference Evaluation and Hybrid Summarization"* (Jayaraghavi R.,
Jayashree L.S.).

This repository reproduces the full pipeline described in the paper:

1. **TF-IDF extractive sentence selection** on Tamil XL-Sum articles.
2. **Hybrid input construction** — extracted sentences + full article — fed to a
   **fine-tuned mT5-small** abstractive summarizer.
3. **Tamil NLI factuality model** — **IndicBERT fine-tuned on Tamil IndicXNLI**
   (entailment / neutral / contradiction), used as a reference-free factuality scorer.
4. **Evaluation**: SentencePiece-tokenized ROUGE-L + NLI entailment scoring for
   extractive-only, abstractive-only, and hybrid summaries. 
5. **SHAP explainability** for the NLI factuality decisions.

## Repository structure

```
.
├── configs/                   
│   ├── mt5_hybrid.yaml
│   ├── mt5_abstractive.yaml
│   ├── extractive.yaml
│   └── nli.yaml
├── src/
│   ├── data/
│   │   ├── prepare_xlsum_tamil.py     
│   │   └── prepare_indicxnli_tamil.py   
│   ├── extractive/
│   │   └── tfidf_extractor.py           
│   ├── summarization/
│   │   ├── train_mt5.py                
│   │   └── generate_summaries.py        
│   ├── nli/
│   │   ├── train_indicbert_nli.py       
│   │   └── nli_scorer.py               
│   ├── evaluation/
│   │   ├── evaluate_rouge.py            
│   │   ├── evaluate_nli_factuality.py   
│   │   └── compare_methods.py          
│   └── explainability/
│       └── shap_nli_explain.py          
├── scripts/
│   ├── run_full_pipeline.sh             
│   └── run_quick_test.sh               
├── requirements.txt
├── CITATION.cff
├── .zenodo.json
└── LICENSE
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Requires a CUDA GPU for full-scale training; `scripts/run_quick_test.sh` runs the entire pipeline
on a tiny subset on CPU in a few minutes, to validate the pipeline end-to-end before
committing to a full run.

## Quick start (smoke test, ~5 min on CPU)

```bash
bash scripts/run_quick_test.sh
```

## Full pipeline

```bash
bash scripts/run_full_pipeline.sh
```

This runs, in order:

1. `src/data/prepare_xlsum_tamil.py` — downloads `csebuetnlp/xlsum` (Tamil config) from the
   Hugging Face Hub; writes `data/xlsum_tamil_{train,validation,test}.jsonl`.
2. `src/data/prepare_indicxnli_tamil.py` — downloads `Divyanshu/indicxnli` (Tamil `ta`
   config); writes `data/indicxnli_tamil_{train,validation,test}.jsonl`.
3. `src/nli/train_indicbert_nli.py` — fine-tunes `ai4bharat/indic-bert` on the Tamil
   IndicXNLI data (5 epochs, lr 3e-5, batch size 32, weight decay 0.01) → `checkpoints/nli/`.
4. `src/summarization/train_mt5.py --mode hybrid` — TF-IDF (k=3) + article → fine-tunes
   `google/mt5-small` (8 epochs, lr 5e-5, batch size 32, max_len 256) → `checkpoints/mt5_hybrid/`.
   Add `--mode abstractive` for the article-only baseline used for comparison.
5. `src/summarization/generate_summaries.py` — produces extractive-only, abstractive-only,
   and hybrid summaries on the held-out test set → `results/generated_summaries.csv`.
6. `src/evaluation/evaluate_rouge.py` — SentencePiece ROUGE-L for each method →
   `results/rouge_scores.csv`.
7. `src/evaluation/evaluate_nli_factuality.py` → `results/nli_scores.csv`.
8. `src/evaluation/compare_methods.py`→ `results/comparison_table.csv`,
   `results/comparison_figure5.png`.
9. `src/explainability/shap_nli_explain.py` — SHAP force plot for a sample premise/hypothesis
   pair → `results/shap_explanation.html`.

## Reported hyperparameters 

| Component | Value |
|---|---|
| mT5-small optimizer | AdamW, lr 5e-5, batch size 32, linear warmup+decay |
| mT5-small max sequence length | 256 tokens |
| mT5-small epochs / eval interval | 8 epochs, eval every 500 steps, early stopping |
| Extractive sentences per article (k) | 3 |
| IndicBERT NLI optimizer | AdamW, lr 3e-5, batch size 32, weight decay 0.01 |
| IndicBERT NLI epochs | 5, early stopping |
| IndicBERT NLI max sequence length | 256 tokens |

## Data

- **XL-Sum (Tamil)**: Hasan et al., 2021 — <https://github.com/csebuetnlp/xlsum> (16,222
  train / 2,027 validation / 2,027 test).
- **IndicXNLI (Tamil)**: Aggarwal et al., 2023 — Tamil-translated XNLI
  (392,702 train / 2,490 validation / 5,010 test).

## Citation

See `CITATION.cff`. If you use this code, please cite the paper and the two source datasets
above (XL-Sum, IndicXNLI).

## License

MIT — see `LICENSE`.
