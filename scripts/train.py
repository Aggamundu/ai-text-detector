"""Fine-tune a transformer encoder to classify text as human (0) or AI (1).

    python scripts/train.py                                   # configs/default.yaml
    python scripts/train.py --config configs/smoke.yaml
    python scripts/train.py --set model.name=microsoft/deberta-v3-base --set train.output_dir=runs/deberta

Outputs (in train.output_dir):
    model/            the fine-tuned model + tokenizer + detector.json (threshold)
    splits/           the exact train/val/test(/unseen) rows used
    config.yaml       the resolved config
    metrics.json      test (and unseen-generator) results
    test_scores.csv   per-document test scores, for error analysis
"""
import argparse
import inspect
import json
import logging
from pathlib import Path

import torch
from transformers import DataCollatorWithPadding, EarlyStoppingCallback, TrainingArguments, set_seed

from detector.config import load_config, save_config
from detector.data import describe, load_csv, pop_holdout, split_data, to_hf_dataset
from detector.inference import META_FILE
from detector.metrics import (binary_report, breakdown, format_report, hf_compute_metrics,
                              probs_from_logits, threshold_at_fpr)
from detector.model import WeightedTrainer, class_weights, load_model, load_tokenizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("train")


def _warmup_kwargs(ratio: float) -> dict:
    """transformers 4.x has `warmup_ratio`; 5.x removed it and accepts a
    float in [0, 1) for `warmup_steps` instead."""
    if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters:
        return {"warmup_ratio": ratio}
    return {"warmup_steps": ratio}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override a config value (repeatable)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    out = Path(cfg.train.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    set_seed(cfg.train.seed)

    # ---- 1. data
    df = load_csv(cfg.data)
    df, unseen_df = pop_holdout(df, cfg.data.holdout_col, cfg.data.holdout_values)
    train_df, val_df, test_df = split_data(df, cfg.data.val_size, cfg.data.test_size, cfg.train.seed)

    splits = out / "splits"
    splits.mkdir(exist_ok=True)
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df), ("unseen", unseen_df)]:
        print(describe(name, d))
        if len(d):
            d.to_csv(splits / f"{name}.csv", index=False)

    # ---- 2. tokenize
    tok = load_tokenizer(cfg.model.name)
    train_ds = to_hf_dataset(train_df, tok, cfg.model.max_len)
    val_ds = to_hf_dataset(val_df, tok, cfg.model.max_len)
    test_ds = to_hf_dataset(test_df, tok, cfg.model.max_len)

    # ---- 3. model + trainer
    model = load_model(cfg.model.name)
    cuda = torch.cuda.is_available()
    # Native bf16 needs Ampere (compute capability 8.x) or newer; older cards use fp16.
    bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8
    if not cuda:
        log.warning("No GPU found - training on CPU will be slow for full-size models.")

    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=cfg.train.epochs,
        learning_rate=cfg.train.lr,
        per_device_train_batch_size=cfg.train.batch_size,
        per_device_eval_batch_size=cfg.train.batch_size * 2,
        gradient_accumulation_steps=cfg.train.grad_accum,
        **_warmup_kwargs(cfg.train.warmup_ratio),
        weight_decay=cfg.train.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="auroc",
        greater_is_better=True,
        save_total_limit=2,
        bf16=bf16,
        fp16=cuda and not bf16,
        logging_steps=50,
        seed=cfg.train.seed,
        report_to="none",
    )
    trainer = WeightedTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=hf_compute_metrics(cfg.eval.target_fpr),
        class_weights=class_weights(train_df["label"]) if cfg.train.class_weighting else None,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.train.early_stopping_patience)],
    )

    # ---- 4. train
    trainer.train()

    # ---- 5. choose the threshold on VALIDATION at the target false-positive rate
    val_scores = probs_from_logits(trainer.predict(val_ds).predictions)
    threshold = threshold_at_fpr(val_df["label"].values, val_scores, cfg.eval.target_fpr)

    # ---- 6. report on TEST (never used for any decision above)
    test_df = test_df.assign(score=probs_from_logits(trainer.predict(test_ds).predictions))
    metrics = {"threshold": threshold, "target_fpr": cfg.eval.target_fpr,
               "test": binary_report(test_df["label"], test_df["score"], threshold)}
    print("\nTEST   ", format_report(metrics["test"]))

    if len(unseen_df):
        unseen_ds = to_hf_dataset(unseen_df, tok, cfg.model.max_len)
        unseen_df = unseen_df.assign(score=probs_from_logits(trainer.predict(unseen_ds).predictions))
        metrics["unseen"] = binary_report(unseen_df["label"], unseen_df["score"], threshold)
        print("UNSEEN ", format_report(metrics["unseen"]), f"  ({cfg.data.holdout_values})")
        unseen_df.to_csv(out / "unseen_scores.csv", index=False)

    for col in cfg.eval.breakdown_by:
        if col in test_df.columns and col != "group":
            print(f"\nTest breakdown by {col}:\n{breakdown(test_df, col, threshold).to_string(index=False)}")

    # ---- 7. save
    model_dir = out / "model"
    trainer.save_model(str(model_dir))
    tok.save_pretrained(str(model_dir))
    (model_dir / META_FILE).write_text(json.dumps(
        {"threshold": threshold, "target_fpr": cfg.eval.target_fpr,
         "max_len": cfg.model.max_len, "base_model": cfg.model.name,
         "normalize": cfg.data.normalize, "min_words": cfg.data.min_words}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    test_df.to_csv(out / "test_scores.csv", index=False)
    print(f"\nSaved model to {model_dir}")


if __name__ == "__main__":
    main()
