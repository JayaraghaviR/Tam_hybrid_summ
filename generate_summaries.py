#!/usr/bin/env python3
"""
Produces extractive-only, abstractive-only, and hybrid summaries for the
test set

- extractive-only: TF-IDF top-k sentences, concatenated (no model).
- abstractive-only: mT5-small fine-tuned on article-only input.
- hybrid: mT5-small fine-tuned on (TF-IDF extract + article) input.

Usage:
    python src/summarization/generate_summaries.py \
        --train_file data/xlsum_tamil_train.jsonl \
        --test_file data/xlsum_tamil_test.jsonl \
        --abstractive_model_dir checkpoints/mt5_abstractive \
        --hybrid_model_dir checkpoints/mt5_hybrid \
        --output_file results/generated_summaries.csv \
        --top_k 3 \
"""
import argparse
import json
import os
import sys

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.extractive.tfidf_extractor import TfidfExtractor  # noqa: E402


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def batched(iterable, n):
    for i in range(0, len(iterable), n):
        yield iterable[i:i + n]


@torch.no_grad()
def generate(model, tokenizer, texts, device, max_source_length=256,
             max_new_tokens=64, num_beams=4, batch_size=16):
    outputs = []
    model.eval()
    for batch in tqdm(list(batched(texts, batch_size)), desc="generating"):
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=max_source_length).to(device)
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams)
        outputs.extend(tokenizer.batch_decode(gen_ids, skip_special_tokens=True))
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train_file", required=True, help="Used to fit the TF-IDF extractor's IDF.")
    ap.add_argument("--test_file", required=True)
    ap.add_argument("--abstractive_model_dir", required=True)
    ap.add_argument("--hybrid_model_dir", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--hybrid_separator", default=" </s> ")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None,
                     help="Only generate for the first N test rows. Omit for the full set.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = _read_jsonl(args.train_file)
    test_rows = _read_jsonl(args.test_file)
    if args.limit is not None:
        test_rows = test_rows[: args.limit]

    extractor = TfidfExtractor()
    extractor.fit([r["text"] for r in train_rows])

    articles = [r["text"] for r in test_rows]
    extractive_summaries = [extractor.extract_joined(a, top_k=args.top_k) for a in articles]
    hybrid_inputs = [
        extractor.build_hybrid_input(a, top_k=args.top_k, hybrid_separator=args.hybrid_separator)
        for a in articles
    ]

    print("Loading abstractive-only model ...")
    abst_tok = AutoTokenizer.from_pretrained(args.abstractive_model_dir)
    abst_model = AutoModelForSeq2SeqLM.from_pretrained(args.abstractive_model_dir).to(device)
    abstractive_summaries = generate(abst_model, abst_tok, articles, device, batch_size=args.batch_size)
    del abst_model
    if device == "cuda":
        torch.cuda.empty_cache()

    print("Loading hybrid model ...")
    hyb_tok = AutoTokenizer.from_pretrained(args.hybrid_model_dir)
    hyb_model = AutoModelForSeq2SeqLM.from_pretrained(args.hybrid_model_dir).to(device)
    hybrid_summaries = generate(hyb_model, hyb_tok, hybrid_inputs, device, batch_size=args.batch_size)
    del hyb_model
    if device == "cuda":
        torch.cuda.empty_cache()

    out_df = pd.DataFrame({
        "id": [r.get("id") for r in test_rows],
        "text": articles,
        "reference_summary": [r["summary"] for r in test_rows],
        "extractive_summary": extractive_summaries,
        "abstractive_summary": abstractive_summaries,
        "hybrid_summary": hybrid_summaries,
    })
    out_df.to_csv(args.output_file, index=False)
    print(f"Wrote {len(out_df)} rows -> {args.output_file}")


if __name__ == "__main__":
    main()
