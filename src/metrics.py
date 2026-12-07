"""Shared scoring helpers so both models are measured the same way.

Follows the README rules: macro F1 and confusion matrices always use explicit
labels 0..42 with zero_division=0, and metrics.csv rows use the README columns.
"""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .config import CLASS_NAMES, NUM_CLASSES, RANDOM_SEED

ALL_LABELS = list(range(NUM_CLASSES))
METRICS_COLUMNS = (
    "model", "condition", "preprocessing", "accuracy", "macro_f1",
    "training_time_seconds", "inference_time_ms", "seed", "split_id",
)


def compute_metrics(y_true, y_pred):
    """Return {'accuracy': ..., 'macro_f1': ...} using the shared label set."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be nonempty and the same length.")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=ALL_LABELS, average="macro", zero_division=0)),
    }


def shared_confusion_matrix(y_true, y_pred):
    """43x43 confusion matrix (rows = true class, columns = predicted class)."""
    return confusion_matrix(y_true, y_pred, labels=ALL_LABELS)


def per_class_accuracy(y_true, y_pred):
    """List of dicts: ClassId, name, count, accuracy (NaN if a class has no images)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = []
    for class_id in ALL_LABELS:
        mask = y_true == class_id
        accuracy = float((y_pred[mask] == class_id).mean()) if mask.any() else float("nan")
        rows.append({"ClassId": class_id, "name": CLASS_NAMES[class_id],
                     "count": int(mask.sum()), "accuracy": accuracy})
    return rows


def most_confused_pairs(y_true, y_pred, top=5):
    """The `top` most common mistakes as (true name, predicted name, count), largest first."""
    matrix = shared_confusion_matrix(y_true, y_pred).copy()
    np.fill_diagonal(matrix, 0)
    order = np.argsort(matrix, axis=None)[::-1][:top]
    pairs = []
    for flat in order:
        true_id, pred_id = np.unravel_index(flat, matrix.shape)
        if matrix[true_id, pred_id] == 0:
            break
        pairs.append((CLASS_NAMES[true_id], CLASS_NAMES[pred_id], int(matrix[true_id, pred_id])))
    return pairs


def append_metrics_row(csv_path, model, condition, preprocessing, accuracy, macro_f1,
                       training_time_seconds, inference_time_ms, split_id, seed=RANDOM_SEED):
    """Append one row to results/metrics.csv (README columns). Creates the header if needed.

    Only adds a line at the end; it never rewrites existing rows.
    """
    for name, value in (("accuracy", accuracy), ("macro_f1", macro_f1)):
        if not 0 <= float(value) <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    if not needs_header and not csv_path.read_bytes().endswith(b"\n"):
        with csv_path.open("a", encoding="utf-8") as handle:
            handle.write("\n")   # keep the new row on its own line
    row = dict(zip(METRICS_COLUMNS, (
        model, condition, preprocessing, float(accuracy), float(macro_f1),
        float(training_time_seconds), float(inference_time_ms), int(seed), split_id,
    )))
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_COLUMNS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
    return row
