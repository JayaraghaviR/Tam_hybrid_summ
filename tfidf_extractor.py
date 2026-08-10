#!/usr/bin/env python3
"""
TF-IDF extractive sentence selection for Tamil articles 

Usage (standalone):
    python src/extractive/tfidf_extractor.py \
        --train_file data/xlsum_tamil_train.jsonl \
        --input_file data/xlsum_tamil_test.jsonl \
        --output_file results/extractive_summaries.jsonl \
        --top_k 3
"""
import argparse
import json
import math
import re
from collections import Counter
from typing import List

# Tamil sentence-final punctuation, plus standard Latin punctuation that also
# appears in transliterated / mixed-script BBC Tamil articles.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def split_sentences(text: str) -> List[str]:
    """Splits Tamil (or mixed Tamil/English) text into sentences.

    Tamil does not always use the Devanagari danda ('।'), but BBC Tamil
    articles typically use standard '.', '?', '!'  as sentence terminators;
    both are handled here.
    """
    text = text.strip().replace("\n", " ")
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    return sentences


def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


class TfidfExtractor:
    """Corpus-fit TF-IDF extractor matching the paper's Eq. in Sec. 3.1."""

    def __init__(self, min_sentence_chars: int = 8):
        self.min_sentence_chars = min_sentence_chars
        self.doc_freq: Counter = Counter()
        self.n_docs: int = 0
        self._fitted = False

    def fit(self, articles: List[str]) -> "TfidfExtractor":
        """Estimates DF(t) and N over a training corpus of articles."""
        self.doc_freq = Counter()
        self.n_docs = len(articles)
        for article in articles:
            terms = set(tokenize(article))
            for t in terms:
                self.doc_freq[t] += 1
        self._fitted = True
        return self

    def idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log(self.n_docs / (df + 1))

    def extract(self, article: str, top_k: int = 3) -> List[str]:
        """Returns the top-k sentences from `article`, in ORIGINAL document
        order (E(A) = {S_(1), S_(2), ..., S_(k)})."""
        if not self._fitted:
            raise RuntimeError("Call .fit(articles) before .extract().")

        sentences = split_sentences(article)
        sentences = [s for s in sentences if len(s) >= self.min_sentence_chars]
        if len(sentences) <= top_k:
            return sentences

        # Term frequency is computed within THIS article (as in the paper:
        # "TF(t, A) is the frequency of term t in article A").
        article_terms = tokenize(article)
        article_tf = Counter(article_terms)

        scored = []
        for idx, sent in enumerate(sentences):
            terms = tokenize(sent)
            if not terms:
                continue
            score = sum(article_tf[t] * self.idf(t) for t in terms) / len(terms)
            scored.append((idx, score, sent))

        top = sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]
        top_in_order = [s for s in sorted(top, key=lambda x: x[0])]
        return [s[2] for s in top_in_order]

    def extract_joined(self, article: str, top_k: int = 3, separator: str = " ") -> str:
        return separator.join(self.extract(article, top_k=top_k))

    def build_hybrid_input(self, article: str, top_k: int = 3,
                            hybrid_separator: str = " </s> ") -> str:
        """Extracted sentences + original article, per Sec. 3.1: 'The
        extracted sentences are combined with the original document to
        construct a hybrid input representation.'"""
        extracted = self.extract_joined(article, top_k=top_k)
        return f"{extracted}{hybrid_separator}{article}"


def _read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train_file", required=True,
                     help="JSONL with a 'text' field; used to fit corpus DF/N.")
    ap.add_argument("--input_file", required=True,
                     help="JSONL with a 'text' field; sentences are extracted from this split.")
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--min_sentence_chars", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None,
                     help="Only process the first N rows of --input_file (quick test).")
    args = ap.parse_args()

    train_rows = _read_jsonl(args.train_file)
    extractor = TfidfExtractor(min_sentence_chars=args.min_sentence_chars)
    extractor.fit([r["text"] for r in train_rows])

    input_rows = _read_jsonl(args.input_file)
    if args.limit is not None:
        input_rows = input_rows[: args.limit]

    with open(args.output_file, "w", encoding="utf-8") as f:
        for row in input_rows:
            extractive_summary = extractor.extract_joined(row["text"], top_k=args.top_k)
            out = dict(row)
            out["extractive_summary"] = extractive_summary
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"Wrote {len(input_rows)} rows -> {args.output_file}")


if __name__ == "__main__":
    main()
