"""Model construction and a Trainer with class-weighted loss."""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

from . import ID2LABEL, LABEL2ID


def load_tokenizer(name: str):
    return AutoTokenizer.from_pretrained(name)


def load_model(name: str):
    """Pretrained encoder + a freshly initialised 2-class head.
    (The 'newly initialized weights' warning on load is expected.)"""
    return AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)


def class_weights(labels) -> torch.Tensor:
    """Inverse-frequency weights: with 80% human data, AI errors cost 4x more."""
    counts = np.maximum(np.bincount(np.asarray(labels, dtype=int), minlength=2), 1)
    return torch.tensor(len(labels) / (2 * counts), dtype=torch.float)


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self.class_weights is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits.float(), labels, weight=self.class_weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss
