"""Scoring text with a trained detector. Long texts are split into
overlapping token windows; the document score is the mean window score."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .text import get_normalizer

META_FILE = "detector.json"


class Detector:
    def __init__(self, model_dir: str | Path, device: str | None = None,
                 stride: int = 128, batch_size: int = 16):
        model_dir = Path(model_dir)
        meta_path = model_dir / META_FILE
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.threshold: float = self.meta.get("threshold", 0.5)
        self.max_len: int = self.meta.get("max_len", 512)
        self.stride = min(stride, self.max_len // 2)
        self.batch_size = batch_size
        # Apply the same normalization the model was trained with.
        self.normalize = get_normalizer(self.meta.get("normalize"))

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()

    @torch.no_grad()
    def _window_probs(self, texts: list[str]) -> list[list[float]]:
        texts = [self.normalize(t) for t in texts]
        enc = self.tok(texts, truncation=True, max_length=self.max_len, stride=self.stride,
                       return_overflowing_tokens=True, padding=True, return_tensors="pt")
        mapping = enc.pop("overflow_to_sample_mapping")
        probs = []
        for j in range(0, enc["input_ids"].shape[0], self.batch_size):
            batch = {k: v[j:j + self.batch_size].to(self.device) for k, v in enc.items()}
            logits = self.model(**batch).logits.float()
            probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu())
        probs = torch.cat(probs)
        return [probs[mapping == k].tolist() for k in range(len(texts))]

    def score_many(self, texts: list[str], progress: bool = False) -> list[float]:
        """P(AI) for each text."""
        it = range(0, len(texts), self.batch_size)
        if progress:
            from tqdm import tqdm
            it = tqdm(it, desc="scoring", unit="batch")
        out: list[float] = []
        for i in it:
            for w in self._window_probs(texts[i:i + self.batch_size]):
                out.append(sum(w) / len(w))
        return out

    def score(self, text: str) -> dict:
        windows = self._window_probs([text])[0]
        p = sum(windows) / len(windows)
        return {"p_ai": p, "is_ai": p >= self.threshold, "threshold": self.threshold,
                "windows": windows, "n_words": len(self.normalize(text).split())}
