import argparse
import json
import math
import os
from datetime import datetime

import numpy as np
import torch
from datasets import Dataset, Value
from scipy.stats import pearsonr
from transformers.trainer_utils import get_last_checkpoint
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.data import ROOT, SEED, emobank_splits

MODEL_NAME = "roberta-base"
DIMS = ["V", "A"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True, help="where to save the model (e.g. Google Drive)")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--max_train_samples", type=int, default=None, help="for test runs only")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--save_steps", type=int, default=0,
                   help="save a checkpoint every N steps and resume from it after a stop (for long CPU runs)")
    return p.parse_args()


def to_dataset(df, mean, std):
    """DataFrame (text, V, A) -> Dataset with standardized float32 labels."""
    y = (df[DIMS].to_numpy(dtype=np.float64) - mean) / std
    ds = Dataset.from_dict({"text": df["text"].tolist(), "labels": y.tolist()})
    try:                                    # datasets >= 4
        from datasets import List as ListFeature
    except ImportError:                     # older datasets versions
        from datasets import Sequence as ListFeature
    return ds.cast_column("labels", ListFeature(Value("float32")))


def regression_metrics(pred_z, true_z, mean, std):
    """Pearson r and RMSE per dimension on the original 1-5 scale."""
    pred = pred_z * std + mean
    true = true_z * std + mean
    out = {}
    for j, d in enumerate(DIMS):
        out[f"pearson_{d}"] = float(pearsonr(pred[:, j], true[:, j]).statistic)
        out[f"rmse_{d}"] = float(np.sqrt(np.mean((pred[:, j] - true[:, j]) ** 2)))
    return out


def main():
    args = parse_args()
    set_seed(args.seed)

    train_df, dev_df, test_df = emobank_splits()
    if args.max_train_samples:
        train_df = train_df.sample(n=args.max_train_samples, random_state=args.seed)

    # standardize with the TRAINING statistics only (no information from dev/test)
    mean = train_df[DIMS].mean().to_numpy()
    std = train_df[DIMS].std().to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    splits = {}
    for name, df in [("train", train_df), ("dev", dev_df), ("test", test_df)]:
        splits[name] = to_dataset(df, mean, std).map(tokenize, batched=True, remove_columns=["text"])

    # 2 outputs + regression -> MSE loss on the two z-scores
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, problem_type="regression",
        id2label={0: "valence", 1: "arousal"}, label2id={"valence": 0, "arousal": 1},
    )
    model.config.target_mean = mean.tolist()
    model.config.target_std = std.tolist()

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        return regression_metrics(np.asarray(preds), np.asarray(labels), mean, std)

    steps_per_epoch = math.ceil(len(splits["train"]) / args.batch_size)
    warmup_steps = int(0.06 * steps_per_epoch * args.epochs)

    # fixed number of epochs, no model selection; dev is only monitored
    training_args = TrainingArguments(
        output_dir="checkpoints/emobank",
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500,
        save_total_limit=1,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=splits["train"],
        eval_dataset=splits["dev"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    # continue from the last checkpoint if a previous run was interrupted
    last_ckpt = None
    if args.save_steps and os.path.isdir("checkpoints/emobank"):
        last_ckpt = get_last_checkpoint("checkpoints/emobank")
        if last_ckpt:
            print(f"Resuming from {last_ckpt}")
    trainer.train(resume_from_checkpoint=last_ckpt)

    dev_metrics = trainer.evaluate()
    test_out = trainer.predict(splits["test"])
    test_metrics = regression_metrics(np.asarray(test_out.predictions),
                                      np.asarray(test_out.label_ids), mean, std)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to: {args.output_dir}")

    result = {
        "model": MODEL_NAME,
        "dataset": "EmoBank (official split)",
        "n_train": len(train_df), "n_dev": len(dev_df), "n_test": len(test_df),
        "test": {k: round(v, 4) for k, v in test_metrics.items()},
        "dev": {k.replace("eval_", ""): round(v, 4) for k, v in dev_metrics.items()
                if k.startswith(("eval_pearson", "eval_rmse"))},
        "target_mean": [round(float(x), 4) for x in mean],
        "target_std": [round(float(x), 4) for x in std],
        "hyperparameters": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
                            "max_length": args.max_length, "seed": args.seed},
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    name = "emobank_test_run_metrics.json" if args.max_train_samples else "emobank_model_metrics.json"
    with open(results_dir / name, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()