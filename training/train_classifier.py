from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from training.label_mapping import APP_CATEGORIES, map_source_category


DEFAULT_DATASET = Path("data/raw/News_Category_Dataset_v3.json")
DEFAULT_MODEL_OUTPUT = Path("models/news_classifier.joblib")
DEFAULT_METRICS_OUTPUT = Path("models/news_classifier_metrics.json")


def _read_jsonl_dataset(dataset_path: Path) -> tuple[list[str], list[str], dict[str, int]]:
    titles: list[str] = []
    labels: list[str] = []
    source_counts: Counter[str] = Counter()

    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line in dataset_file:
            record = json.loads(line)
            source_category = str(record.get("category", ""))
            label = map_source_category(source_category)
            if label is None:
                continue

            headline = str(record.get("headline", "")).strip()
            if not headline:
                continue

            titles.append(headline)
            labels.append(label)
            source_counts[source_category] += 1

    return titles, labels, dict(sorted(source_counts.items()))


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.9,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LinearSVC(class_weight="balanced", C=1.0)),
        ]
    )


def train_and_evaluate(
    dataset_path: Path,
    model_output: Path,
    metrics_output: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    titles, labels, source_counts = _read_jsonl_dataset(dataset_path)
    if not titles:
        raise ValueError(f"No labelled training rows found in {dataset_path}")

    train_titles, test_titles, train_labels, test_labels = train_test_split(
        titles,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    model = build_pipeline()
    model.fit(train_titles, train_labels)
    predictions = model.predict(test_titles)

    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        test_labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        test_labels,
        predictions,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        test_labels,
        predictions,
        labels=list(APP_CATEGORIES),
        output_dict=True,
        zero_division=0,
    )

    metrics: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "model_path": str(model_output),
        "target": "headline-only broad news category classification",
        "model": "TF-IDF word/bigram features + LinearSVC",
        "input_features": ["headline"],
        "categories": list(APP_CATEGORIES),
        "source_category_mapping": "training/label_mapping.py",
        "split": {
            "strategy": "stratified row split",
            "test_size": test_size,
            "random_state": random_state,
        },
        "rows": {
            "total": len(titles),
            "train": len(train_titles),
            "test": len(test_titles),
        },
        "label_distribution": dict(sorted(Counter(labels).items())),
        "source_category_distribution": source_counts,
        "accuracy": accuracy_score(test_labels, predictions),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "per_category": report,
        "confusion_matrix": {
            "labels": list(APP_CATEGORIES),
            "matrix": confusion_matrix(
                test_labels,
                predictions,
                labels=list(APP_CATEGORIES),
            ).tolist(),
        },
    }

    model_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_output)
    metrics_output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the headline-only news category classifier."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS_OUTPUT)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train_and_evaluate(
        dataset_path=args.dataset,
        model_output=args.model_output,
        metrics_output=args.metrics_output,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(f"Accuracy: {metrics['accuracy']:.4%}")
    print(f"Macro F1: {metrics['macro_f1']:.4%}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4%}")
    print(f"Model saved to: {args.model_output}")
    print(f"Metrics saved to: {args.metrics_output}")


if __name__ == "__main__":
    main()
