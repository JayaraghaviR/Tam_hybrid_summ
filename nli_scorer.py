#!/usr/bin/env python3
"""
Reference-free factuality scoring using the fine-tuned Tamil NLI model

"""
import re
from typing import List

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


def split_sentences(text: str) -> List[str]:
    text = text.strip().replace("\n", " ")
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


class TamilNLIScorer:
    def __init__(self, model_dir: str, device: str = None, batch_size: int = 32,
                 max_length: int = 256):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.batch_size = batch_size
        self.max_length = max_length
        # id2label was saved by train_indicbert_nli.py; fall back to the
        # paper's convention (0=entailment) if missing.
        id2label = getattr(self.model.config, "id2label", None) or {}
        self.entailment_id = 0
        for idx, name in id2label.items():
            if str(name).lower().startswith("entail"):
                self.entailment_id = int(idx)
                break

    @torch.no_grad()
    def entailment_probs(self, premises: List[str], hypotheses: List[str]) -> List[float]:
        """P(entailment | premise, hypothesis) for parallel lists of pairs."""
        probs = []
        for i in range(0, len(premises), self.batch_size):
            p_batch = premises[i:i + self.batch_size]
            h_batch = hypotheses[i:i + self.batch_size]
            inputs = self.tokenizer(p_batch, h_batch, return_tensors="pt", padding=True,
                                     truncation=True, max_length=self.max_length).to(self.device)
            logits = self.model(**inputs).logits
            batch_probs = F.softmax(logits, dim=-1)[:, self.entailment_id]
            probs.extend(batch_probs.tolist())
        return probs

    def score_summary(self, source_document: str, summary: str) -> float:
        """Document-level factuality score for one (source, summary) pair,
        per Eq. 3.3: average, over summary sentences, of the max entailment
        probability against any source sentence."""
        source_sentences = split_sentences(source_document)
        summary_sentences = split_sentences(summary)
        if not source_sentences or not summary_sentences:
            return 0.0

        sentence_scores = []
        for s_j in summary_sentences:
            premises = source_sentences
            hypotheses = [s_j] * len(source_sentences)
            probs = self.entailment_probs(premises, hypotheses)
            sentence_scores.append(max(probs))

        return float(sum(sentence_scores) / len(sentence_scores))

    def score_corpus(self, source_documents: List[str], summaries: List[str]) -> List[float]:
        return [self.score_summary(d, s) for d, s in zip(source_documents, summaries)]
