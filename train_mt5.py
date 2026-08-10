#!/usr/bin/env python3
"""
Fine-tunes mT5-small on the Tamil XL-Sum dataset 

"""
import argparse
import json
import os
import sys

import numpy as np
import yaml
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.extractive.tfidf_extractor import TfidfExtractor  # noqa: E402


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_config(path, overrides):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


def build_rouge_metric(tokenizer):
    from rouge_score import rouge_scorer

    class SPTokenizer:
        """Uses mT5's own SentencePiece tokenizer for ROUGE, so the metric
        is computed with the same subword granularity that is appropriate
        for agglutinative Tamil (rather than English whitespace tokens)."""

        def tokenize(self, text):
            return tokenizer.tokenize(text)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False, tokenizer=SPTokenizer())

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        scores = [scorer.score(l, p)["rougeL"].fmeasure for l, p in zip(decoded_labels, decoded_preds)]
        return {"rougeL": float(np.mean(scores))}

    return compute_metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--validation_file", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--mode", choices=["hybrid", "abstractive"], default=None,
                     help="Overrides `mode` in the config file.")
    ap.add_argument("--limit_train", type=int, default=None, help="Quick-test row cap.")
    ap.add_argument("--limit_eval", type=int, default=None, help="Quick-test row cap.")
    args = ap.parse_args()

    cfg = load_config(args.config, {"mode": args.mode})
    set_seed(cfg.get("seed", 42))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name_or_path"])

    train_rows = _read_jsonl(args.train_file)
    val_rows = _read_jsonl(args.validation_file)
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
    if args.limit_eval:
        val_rows = val_rows[: args.limit_eval]

    mode = cfg["mode"]
    extractor = None
    if mode == "hybrid":
        extractor = TfidfExtractor()
        extractor.fit([r["text"] for r in train_rows])

    def build_input(article: str) -> str:
        if mode == "hybrid":
            return extractor.build_hybrid_input(
                article, top_k=cfg.get("top_k_sentences", 3),
                hybrid_separator=cfg.get("hybrid_separator", " </s> "),
            )
        return article

    def to_hf_dataset(rows):
        return Dataset.from_dict({
            "input_text": [build_input(r["text"]) for r in rows],
            "target_text": [r["summary"] for r in rows],
        })

    train_ds = to_hf_dataset(train_rows)
    val_ds = to_hf_dataset(val_rows)

    max_src = cfg.get("max_source_length", 256)
    max_tgt = cfg.get("max_target_length", 64)

    def preprocess(batch):
        model_inputs = tokenizer(batch["input_text"], max_length=max_src, truncation=True)
        labels = tokenizer(text_target=batch["target_text"], max_length=max_tgt, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_ds = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        learning_rate=cfg.get("learning_rate", 5e-5),
        per_device_train_batch_size=cfg.get("train_batch_size", 32),
        per_device_eval_batch_size=cfg.get("eval_batch_size", 32),
        num_train_epochs=cfg.get("num_train_epochs", 8),
        warmup_ratio=cfg.get("warmup_ratio", 0.06),
        weight_decay=cfg.get("weight_decay", 0.0),
        eval_strategy="steps",
        eval_steps=cfg.get("eval_steps", 500),
        save_strategy="steps",
        save_steps=cfg.get("save_steps", 500),
        logging_steps=cfg.get("logging_steps", 100),
        predict_with_generate=True,
        generation_max_length=cfg.get("generation_max_length", 64),
        generation_num_beams=cfg.get("generation_num_beams", 4),
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        save_total_limit=2,
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=build_rouge_metric(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.get("early_stopping_patience", 3))],
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[{mode}] model + tokenizer saved -> {args.output_dir}")


if __name__ == "__main__":
    main()
