#!/usr/bin/env python3
"""
Fine-tunes IndicBERT (ai4bharat/indic-bert) on the Tamil IndicXNLI dataset to
build the paper's Tamil-specific NLI factuality model 
"""
import argparse
import json

import numpy as np
import yaml
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

ID2LABEL = {0: "entailment", 1: "neutral", 2: "contradiction"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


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


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--validation_file", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--limit_train", type=int, default=None, help="Quick-test row cap.")
    ap.add_argument("--limit_eval", type=int, default=None, help="Quick-test row cap.")
    args = ap.parse_args()

    cfg = load_config(args.config, {})
    set_seed(cfg.get("seed", 42))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name_or_path"], num_labels=cfg.get("num_labels", 3),
        id2label=ID2LABEL, label2id=LABEL2ID,
    )

    train_rows = _read_jsonl(args.train_file)
    val_rows = _read_jsonl(args.validation_file)
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
    if args.limit_eval:
        val_rows = val_rows[: args.limit_eval]

    max_len = cfg.get("max_seq_length", 256)

    def to_hf_dataset(rows):
        ds = Dataset.from_dict({
            "premise": [r["premise"] for r in rows],
            "hypothesis": [r["hypothesis"] for r in rows],
            "label": [int(r["label"]) for r in rows],
        })

        def tok(batch):
            enc = tokenizer(batch["premise"], batch["hypothesis"],
                             truncation=True, max_length=max_len)
            enc["labels"] = batch["label"]
            return enc

        return ds.map(tok, batched=True, remove_columns=ds.column_names)

    train_ds = to_hf_dataset(train_rows)
    val_ds = to_hf_dataset(val_rows)

    collator = DataCollatorWithPadding(tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=cfg.get("learning_rate", 3e-5),
        per_device_train_batch_size=cfg.get("train_batch_size", 32),
        per_device_eval_batch_size=cfg.get("eval_batch_size", 64),
        num_train_epochs=cfg.get("num_train_epochs", 5),
        weight_decay=cfg.get("weight_decay", 0.01),
        warmup_ratio=cfg.get("warmup_ratio", 0.06),
        eval_strategy=cfg.get("eval_strategy", "epoch"),
        save_strategy=cfg.get("eval_strategy", "epoch"),
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.get("early_stopping_patience", 2))],
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("Final validation metrics:", metrics)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"NLI model + tokenizer saved -> {args.output_dir}")


if __name__ == "__main__":
    main()
