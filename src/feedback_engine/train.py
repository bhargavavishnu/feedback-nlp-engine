"""Fine-tune Hugging Face Transformer + topic classifier on 10,000 product reviews and benchmark preprocessing speedup."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from feedback_engine.dashboard import generate_dashboards
from feedback_engine.dataset import build_product_review_dataset
from feedback_engine.preprocess import preprocess_batch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_NAME = os.getenv("MODEL_NAME", "distilbert-base-uncased")


def _select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _benchmark_training_step_time(
    texts_raw: list[str],
    texts_clean: list[str],
    labels: list[int],
    tokenizer,
    sample_size: int = 2000,
) -> dict[str, float]:
    """Compare 1-epoch training wall time on raw padded text (max_len=256) vs preprocessed compact text (dynamic max_len=128)."""
    sub_raw = texts_raw[:sample_size]
    sub_clean = texts_clean[:sample_size]
    sub_labels = labels[:sample_size]

    def _run_one_epoch(text_list: list[str], max_length: int, dynamic_padding: bool, tag: str) -> float:
        ds = Dataset.from_dict({"text": text_list, "label": sub_labels})
        tok_ds = ds.map(
            lambda batch: tokenizer(
                batch["text"],
                truncation=True,
                max_length=max_length,
                padding=False if dynamic_padding else "max_length",
            ),
            batched=True,
            remove_columns=["text"],
        )
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        args = TrainingArguments(
            output_dir=str(ROOT_DIR / "artifacts" / "checkpoints" / f"bench_{tag}"),
            per_device_train_batch_size=32,
            num_train_epochs=1,
            learning_rate=3e-5,
            logging_strategy="no",
            save_strategy="no",
            report_to="none",
            use_cpu=False,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tok_ds,
            data_collator=DataCollatorWithPadding(tokenizer) if dynamic_padding else None,
        )
        t0 = time.perf_counter()
        trainer.train()
        return round(time.perf_counter() - t0, 2)

    raw_s = _run_one_epoch(sub_raw, max_length=256, dynamic_padding=False, tag="raw")
    clean_s = _run_one_epoch(sub_clean, max_length=128, dynamic_padding=True, tag="clean")
    speedup_pct = round(((raw_s - clean_s) / max(raw_s, 1e-6)) * 100.0, 2)
    return {
        "benchmark_sample_size": sample_size,
        "raw_text_1epoch_seconds": raw_s,
        "preprocessed_1epoch_seconds": clean_s,
        "training_time_reduction_pct": speedup_pct,
    }


def main() -> None:
    data_dir = ROOT_DIR / "data"
    artifacts_dir = ROOT_DIR / "artifacts"
    model_dir = artifacts_dir / "model"
    dashboards_dir = artifacts_dir / "dashboards"
    eval_dir = ROOT_DIR / "eval"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    device = _select_device()
    print(f"Using compute device: {device} | Base model: {MODEL_NAME}")

    prepared = build_product_review_dataset(total_samples=10000, test_ratio=0.2, save_dir=data_dir)
    train_df = prepared.train_df
    test_df = prepared.test_df
    full_df = pd.concat([train_df, test_df], ignore_index=True)

    # Preprocess train and test text with spaCy/NLTK pipeline.
    t_prep = time.perf_counter()
    train_raw = train_df["text"].astype(str).tolist()
    test_raw = test_df["text"].astype(str).tolist()
    train_clean = preprocess_batch(train_raw)
    test_clean = preprocess_batch(test_raw)
    prep_seconds = round(time.perf_counter() - t_prep, 2)

    avg_raw_words = round(float(np.mean([len(t.split()) for t in train_raw])), 1)
    avg_clean_words = round(float(np.mean([len(t.split()) for t in train_clean])), 1)
    token_reduction_pct = round(((avg_raw_words - avg_clean_words) / max(avg_raw_words, 1e-6)) * 100.0, 2)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # 1. Benchmark preprocessing training time speedup
    bench = _benchmark_training_step_time(
        train_raw,
        train_clean,
        train_df["sentiment_label"].astype(int).tolist(),
        tokenizer=tokenizer,
        sample_size=2000,
    )
    print("Benchmark:", bench)

    # 2. Full fine-tuning run (8,000 train / 2,000 held-out test)
    train_ds = Dataset.from_dict(
        {"text": train_clean, "label": train_df["sentiment_label"].astype(int).tolist()}
    ).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=160),
        batched=True,
        remove_columns=["text"],
    )
    test_ds = Dataset.from_dict(
        {"text": test_clean, "label": test_df["sentiment_label"].astype(int).tolist()}
    ).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=160),
        batched=True,
        remove_columns=["text"],
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )

    def _compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
        }

    train_args = TrainingArguments(
        output_dir=str(artifacts_dir / "checkpoints" / "full"),
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        num_train_epochs=2,
        learning_rate=3e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_compute_metrics,
    )
    t_train = time.perf_counter()
    trainer.train()
    full_train_seconds = round(time.perf_counter() - t_train, 2)

    pred_output = trainer.predict(test_ds)
    test_preds = np.argmax(pred_output.predictions, axis=-1)
    test_labels = test_df["sentiment_label"].astype(int).to_numpy()

    sentiment_acc = round(float(accuracy_score(test_labels, test_preds)), 4)
    sentiment_f1 = round(float(f1_score(test_labels, test_preds, average="macro")), 4)
    cm = confusion_matrix(test_labels, test_preds).tolist()
    cls_rep = classification_report(
        test_labels, test_preds, target_names=["negative", "positive"], output_dict=True
    )

    # Save fine-tuned model + tokenizer for FastAPI inference.
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    # 3. Train & evaluate product feedback topic classifier
    topic_clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, C=2.0)),
        ]
    )
    topic_clf.fit(train_clean, train_df["topic"].tolist())
    topic_preds = topic_clf.predict(test_clean)
    topic_acc = round(float(accuracy_score(test_df["topic"].tolist(), topic_preds)), 4)
    joblib.dump(topic_clf, artifacts_dir / "topic_classifier.joblib")

    metrics = {
        "dataset": "fancyzhx/amazon_polarity (10,000 balanced product reviews)",
        "total_reviews": int(len(full_df)),
        "train_reviews": int(len(train_df)),
        "test_reviews": int(len(test_df)),
        "compute_device": device,
        "base_model": MODEL_NAME,
        "preprocessing_seconds": prep_seconds,
        "avg_raw_words": avg_raw_words,
        "avg_preprocessed_words": avg_clean_words,
        "token_length_reduction_pct": token_reduction_pct,
        "preprocessing_benchmark": bench,
        "full_training_seconds": full_train_seconds,
        "held_out_sentiment_accuracy": sentiment_acc,
        "held_out_sentiment_f1_macro": sentiment_f1,
        "held_out_topic_accuracy": topic_acc,
        "confusion_matrix": cm,
        "classification_report": cls_rep,
        "complaint_themes": prepared.complaint_themes,
    }

    dash_paths = generate_dashboards(full_df, metrics, dashboards_dir)
    metrics["dashboards"] = dash_paths
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    themes_md = "\n".join(
        f"- **{t['theme']}** ({t['share_of_negative_reviews']:.1%} of negative reviews, "
        f"top terms: `{', '.join(t['top_terms'][:5])}`)\n"
        f"  - *Recommendation:* {t['product_recommendation']}"
        for t in prepared.complaint_themes
    )
    md = f"""# Feedback Engine Training & Evaluation Report

- **Dataset:** `{metrics['dataset']}` ({metrics['total_reviews']:,} reviews: {metrics['train_reviews']:,} train / {metrics['test_reviews']:,} held-out test)
- **Device & Base Transformer:** `{device}` | `{MODEL_NAME}` (2 epochs, `lr=3e-5`)
- **Held-Out Sentiment Accuracy:** **{sentiment_acc:.2%}** (Macro F1: **{sentiment_f1:.2%}**)
- **Held-Out Topic Classification Accuracy:** **{topic_acc:.2%}**
- **Full Training Wall Time:** {full_train_seconds} s

## NLP Preprocessing Benchmark (`spaCy` + `NLTK`)

- **Average Word Count:** {avg_raw_words} words (raw) -> {avg_clean_words} words (preprocessed, `{token_reduction_pct:+.1f}%`)
- **1-Epoch Timing Benchmark (`n={bench['benchmark_sample_size']}`):** {bench['raw_text_1epoch_seconds']}s (raw) vs **{bench['preprocessed_1epoch_seconds']}s** (preprocessed) -> **{bench['training_time_reduction_pct']:+.1f}% training time reduction**

## Top 3 Recurring Complaint Themes (NMF Topic Clustering)

{themes_md}
"""
    (eval_dir / "results.md").write_text(md, encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
