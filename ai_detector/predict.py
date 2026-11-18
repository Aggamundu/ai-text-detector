"""
Score text with a model trained by train.py. Long documents are split into
overlapping 512-token windows; each window is scored and the scores averaged.

Usage:
    python predict.py --model model_out/final --text "Some text to check..."
    python predict.py --model model_out/final --file essay.txt
"""
import argparse
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def score(text, model, tok, max_len=512, stride=128):
    enc = tok(text, truncation=True, max_length=max_len, stride=stride,
              return_overflowing_tokens=True, padding=True, return_tensors="pt")
    enc.pop("overflow_to_sample_mapping", None)
    with torch.no_grad():
        logits = model(**{k: v.to(model.device) for k, v in enc.items()}).logits
    window_probs = torch.softmax(logits, dim=-1)[:, 1].tolist()
    return sum(window_probs) / len(window_probs), window_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--file")
    args = ap.parse_args()

    text = args.text if args.text else open(args.file, encoding="utf-8").read()
    if len(text.split()) < 50:
        print("Warning: under 50 words - scores on short text are unreliable.")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    if torch.cuda.is_available():
        model.cuda()

    with open(f"{args.model}/threshold.json") as f:
        threshold = json.load(f)["threshold"]

    p, windows = score(text, model, tok)
    print(f"P(AI) = {p:.3f}   threshold = {threshold:.3f}   "
          f"-> {'LIKELY AI' if p >= threshold else 'likely human'}")
    if len(windows) > 1:
        print("per-window:", ", ".join(f"{w:.2f}" for w in windows))


if __name__ == "__main__":
    main()
