import argparse
import json
from pathlib import Path
import numpy as np
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from mac_spider.handlers.registry import INTENT_LABELS

MODEL_NAME = "answerdotai/ModernBERT-base"
DEFAULT_MODEL_DIR = Path("models/modernbert-router")
DATA_DIR = Path("data")
FEEDBACK_FILE = DATA_DIR / "feedback_queries.tsv"


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_feedback_rows(feedback_path: Path, oversample: int = 3) -> list[dict]:
    """Loads user-corrected queries from feedback_queries.tsv and oversamples them."""
    if not feedback_path.exists():
        return []

    label_to_id = {label: idx for idx, label in enumerate(INTENT_LABELS)}
    rows = []
    with open(feedback_path, "r", encoding="utf-8") as f:
        for line in f:
            clean = line.strip()
            if not clean or clean.startswith("#"):
                continue
            parts = clean.split(maxsplit=1)
            if len(parts) == 2 and parts[0] in label_to_id:
                intent, text = parts[0], parts[1].strip()
                item = {"text": text, "label": label_to_id[intent], "intent": intent}
                rows.extend([item] * oversample)
    return rows


def train_router(
    output_dir: Path = DEFAULT_MODEL_DIR,
    retrain_with_feedback: bool = False,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 3e-5,
) -> dict:
    train_rows = _load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = _load_jsonl(DATA_DIR / "val.jsonl")
    test_rows = _load_jsonl(DATA_DIR / "test.jsonl")

    if retrain_with_feedback:
        fb_rows = _load_feedback_rows(FEEDBACK_FILE, oversample=3)
        print(f"Blending {len(fb_rows)} oversampled feedback examples into replay buffer...")
        train_rows.extend(fb_rows)
        epochs = 3  # Shorter pass for fast active-learning updates

    id2label = {idx: label for idx, label in enumerate(INTENT_LABELS)}
    label2id = {label: idx for idx, label in enumerate(INTENT_LABELS)}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, max_length=128)

    train_ds = Dataset.from_list(train_rows).map(tokenize_fn, batched=True)
    val_ds = Dataset.from_list(val_rows).map(tokenize_fn, batched=True)
    test_ds = Dataset.from_list(test_rows).map(tokenize_fn, batched=True)

    # Start from existing checkpoint during feedback retraining so weights adapt smoothly
    init_weights = str(output_dir) if (retrain_with_feedback and (output_dir / "config.json").exists()) else MODEL_NAME

    model = AutoModelForSequenceClassification.from_pretrained(
        init_weights,
        num_labels=len(INTENT_LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    def compute_metrics(eval_pred) -> dict:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        macro_f1 = f1_score(labels, preds, average="macro")
        acc = (preds == labels).mean()
        return {"accuracy": float(acc), "macro_f1": float(macro_f1)}

    steps_per_epoch = max(1, len(train_ds) // batch_size)
    warmup_steps = max(1, int(0.1 * steps_per_epoch * epochs))

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        logging_steps=10,
        save_total_limit=1,
        report_to="none",
        # MPS uses float32 cleanly on M2 without fp16 scaler quirks
        fp16=False,
        bf16=False,
    )


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Save final best model & tokenizer
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Evaluate on held-out test split
    test_out = trainer.predict(test_ds)
    test_preds = np.argmax(test_out.predictions, axis=-1)
    test_labels = test_out.label_ids

    print("\n" + "=" * 64)
    print("HELD-OUT TEST SET REPORT")
    print("=" * 64)
    print(classification_report(test_labels, test_preds, target_names=INTENT_LABELS, digits=3))

    cm = confusion_matrix(test_labels, test_preds)
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm)

    return {
        "model_dir": str(output_dir),
        "test_macro_f1": round(float(f1_score(test_labels, test_preds, average="macro")), 4),
        "train_samples": len(train_rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or update ModernBERT intent router.")
    parser.add_argument("--retrain", action="store_true", help="Retrain with feedback_queries.tsv replay buffer")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    stats = train_router(retrain_with_feedback=args.retrain, epochs=args.epochs)
    print(f"\nDone! Saved router to {stats['model_dir']} (Test Macro-F1: {stats['test_macro_f1']})")
