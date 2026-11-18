"""
Fine-tune a transformer encoder to classify text as human (0) or AI (1).

Input: a CSV with columns
    text   - the document
    label  - 0 = human, 1 = AI
    group  - (optional but strongly recommended) what to split on so the
             same source never lands in both train and test: e.g. the
             generator name, the domain, or the prompt/topic id shared by a
             human text and its AI "mirror".

Usage:
    python train.py --data data.csv --out model_out
    python train.py --data data.csv --model microsoft/deberta-v3-base
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)


# ---------------------------------------------------------------- metrics
def tpr_at_fpr(labels, scores, target_fpr=0.01):
    """Highest true-positive rate reachable while keeping FPR <= target.
    Returns (tpr, threshold)."""
    fpr, tpr, thr = roc_curve(labels, scores)
    i = np.where(fpr <= target_fpr)[0][-1]
    return float(tpr[i]), float(thr[i])


def ai_probs(logits):
    return torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    p = ai_probs(logits)
    tpr, _ = tpr_at_fpr(labels, p, 0.01)
    return {
        "auroc": roc_auc_score(labels, p),
        "tpr_at_1pct_fpr": tpr,
        "accuracy@0.5": float(((p >= 0.5) == labels).mean()),
    }


# ------------------------------------------------------------------- data
def load_and_clean(path, min_words):
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset="text")              # leakage killer #1
    df = df[df["text"].str.split().str.len() >= min_words]  # too short = noise
    return df.reset_index(drop=True)


def split(df, seed):
    """80/10/10 split. If a 'group' column exists, whole groups stay together
    (leakage killer #2), so test scores reflect *unseen* sources."""
    if "group" in df.columns:
        g1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        tr_idx, rest_idx = next(g1.split(df, groups=df["group"]))
        rest = df.iloc[rest_idx]
        g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
        va_idx, te_idx = next(g2.split(rest, groups=rest["group"]))
        return df.iloc[tr_idx], rest.iloc[va_idx], rest.iloc[te_idx]
    print("WARNING: no 'group' column - using a random split; scores will be optimistic.")
    tr, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    return tr, va, te


# ------------------------------------------------------- weighted trainer
class WeightedTrainer(Trainer):
    """Cross-entropy with class weights, so an imbalanced dataset
    (e.g. 80% human) doesn't push the model to always say 'human'."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device)
        )
        return (loss, outputs) if return_outputs else loss


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="model_out")
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--min_words", type=int, default=50)
    ap.add_argument("--target_fpr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # 1. Data
    df = load_and_clean(args.data, args.min_words)
    train_df, val_df, test_df = split(df, args.seed)
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"{name:5s}: {len(d):6d} docs, {d['label'].mean():.1%} AI")

    # 2. Tokenize (truncate to max_len; predict.py handles long docs by chunking)
    tok = AutoTokenizer.from_pretrained(args.model)

    def to_ds(d):
        ds = Dataset.from_pandas(d[["text", "label"]].rename(columns={"label": "labels"}),
                                 preserve_index=False)
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_len),
                      batched=True, remove_columns=["text"])

    train_ds, val_ds, test_ds = to_ds(train_df), to_ds(val_df), to_ds(test_df)

    # 3. Model: pretrained encoder + fresh 2-class classification head
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2,
        id2label={0: "human", 1: "ai"}, label2id={"human": 0, "ai": 1},
    )

    counts = np.bincount(train_df["label"], minlength=2)
    class_weights = torch.tensor(len(train_df) / (2 * counts), dtype=torch.float)

    # 4. Train
    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="auroc",
        save_total_limit=2,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        logging_steps=50,
        seed=args.seed,
        report_to="none",
    )
    trainer = WeightedTrainer(
        model=model, args=targs,
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )
    trainer.train()

    # 5. Pick the decision threshold on VALIDATION at the target FPR...
    val_p = ai_probs(trainer.predict(val_ds).predictions)
    _, threshold = tpr_at_fpr(val_df["label"].values, val_p, args.target_fpr)

    # 6. ...then report honestly on TEST, which was never used for any choice.
    test_p = ai_probs(trainer.predict(test_ds).predictions)
    y = test_df["label"].values
    pred = test_p >= threshold
    report = {
        "threshold": threshold,
        "test_auroc": roc_auc_score(y, test_p),
        "test_tpr": float(pred[y == 1].mean()),   # share of AI caught
        "test_fpr": float(pred[y == 0].mean()),   # share of humans falsely accused
    }
    print(json.dumps(report, indent=2))

    trainer.save_model(f"{args.out}/final")
    tok.save_pretrained(f"{args.out}/final")
    with open(f"{args.out}/final/threshold.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
