#!/usr/bin/env python3
"""
SHAP-based explainability for a single premise/hypothesis NLI decision

Usage:
    python src/explainability/shap_nli_explain.py \
        --nli_model_dir checkpoints/nli \
        --premise "சென்னை தமிழ்நாட்டின் தலைநகரம் மற்றும் இந்தியாவின் நான்காவது பெரிய மெட்ரோபாலிட்டன் நகரம் ஆகும்." \
        --hypothesis "சென்னை, தமிழ்நாட்டின் தலைநகரம்." \
        --output_html results/shap_explanation.html
"""
import argparse

import shap
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nli_model_dir", required=True)
    ap.add_argument("--premise", required=True)
    ap.add_argument("--hypothesis", required=True)
    ap.add_argument("--output_html", required=True)
    ap.add_argument("--max_length", type=int, default=256)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.nli_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.nli_model_dir).to(device)
    model.eval()

    id2label = getattr(model.config, "id2label", {0: "entailment", 1: "neutral", 2: "contradiction"})
    entailment_id = next((int(i) for i, n in id2label.items() if str(n).lower().startswith("entail")), 0)

    def predict_proba(texts):
        # `texts` are "premise [SEP] hypothesis" strings produced by SHAP's
        # masker; we re-split on the tokenizer's sep token for scoring.
        sep = tokenizer.sep_token or "[SEP]"
        premises, hyps = [], []
        for t in texts:
            if sep in t:
                p, h = t.split(sep, 1)
            else:
                p, h = t, ""
            premises.append(p)
            hyps.append(h)
        with torch.no_grad():
            inputs = tokenizer(premises, hyps, return_tensors="pt", padding=True,
                                truncation=True, max_length=args.max_length).to(device)
            logits = model(**inputs).logits
            probs = F.softmax(logits, dim=-1)
        return probs.cpu().numpy()

    sep = tokenizer.sep_token or "[SEP]"
    joined_input = f"{args.premise}{sep}{args.hypothesis}"

    masker = shap.maskers.Text(tokenizer=r"\w+")
    explainer = shap.Explainer(predict_proba, masker, output_names=[id2label[i] for i in range(len(id2label))])
    shap_values = explainer([joined_input])

    html = shap.plots.text(shap_values[0, :, entailment_id], display=False)
    with open(args.output_html, "w", encoding="utf-8") as f:
        f.write(html)

    probs = predict_proba([joined_input])[0]
    print("Premise:   ", args.premise)
    print("Hypothesis:", args.hypothesis)
    for i, name in id2label.items():
        print(f"  P({name}) = {probs[int(i)]:.4f}")
    print(f"Saved SHAP force plot -> {args.output_html}")


if __name__ == "__main__":
    main()
