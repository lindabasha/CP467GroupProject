"""Tests for the added helpers. Separate from test_setup.py so nothing there changes."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, NUM_CLASSES, get_class_name
from src.data_utils import class_distribution
from src.degradations import add_salt_and_pepper, adjust_contrast, apply_clahe
from src.metrics import (
    METRICS_COLUMNS, append_metrics_row, compute_metrics, most_confused_pairs,
    per_class_accuracy, shared_confusion_matrix,
)


class ClassNameTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(len(CLASS_NAMES), NUM_CLASSES)
        self.assertEqual(get_class_name(14), "Stop")
        with self.assertRaises(ValueError):
            get_class_name(43)

    def test_class_distribution(self):
        table = class_distribution(pd.DataFrame({"ClassId": [0, 0, 14, 42]}))
        self.assertEqual(len(table), NUM_CLASSES)
        self.assertEqual(int(table.loc[0, "count"]), 2)
        self.assertEqual(table.loc[14, "name"], "Stop")
        self.assertAlmostEqual(table["percent"].sum(), 100.0)


class ExtraTransformTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.rgb = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        self.gray_float = rng.random((32, 32))

    def test_types_shapes_and_nonmutation(self):
        for function in (adjust_contrast, add_salt_and_pepper, apply_clahe):
            for image in (self.rgb, self.gray_float):
                original = image.copy()
                result = function(image)
                self.assertEqual((result.shape, result.dtype), (image.shape, image.dtype))
                self.assertTrue(0 <= result.min() and result.max() <= (255 if image.dtype == np.uint8 else 1))
                np.testing.assert_array_equal(image, original)

    def test_behaviour(self):
        self.assertLess(adjust_contrast(self.rgb, 0.3).std(), self.rgb.std())
        np.testing.assert_array_equal(adjust_contrast(self.rgb, 1.0), self.rgb)
        np.testing.assert_array_equal(add_salt_and_pepper(self.rgb, 0.0), self.rgb)
        np.testing.assert_array_equal(add_salt_and_pepper(self.rgb, 0.1, seed=1),
                                      add_salt_and_pepper(self.rgb, 0.1, seed=1))
        dark = (self.rgb // 4).astype(np.uint8)
        self.assertGreater(apply_clahe(dark).mean(), dark.mean())

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            adjust_contrast(self.rgb, -1)
        with self.assertRaises(ValueError):
            add_salt_and_pepper(self.rgb, 2)
        with self.assertRaises(ValueError):
            apply_clahe(self.rgb, tile_grid_size=0)


class MetricsTests(unittest.TestCase):
    def test_scores(self):
        y_true = [0, 0, 1, 14]
        y_pred = [0, 1, 1, 14]
        scores = compute_metrics(y_true, y_pred)
        self.assertAlmostEqual(scores["accuracy"], 0.75)
        self.assertTrue(0 <= scores["macro_f1"] <= 1)
        self.assertEqual(shared_confusion_matrix(y_true, y_pred).shape, (NUM_CLASSES, NUM_CLASSES))
        per_class = per_class_accuracy(y_true, y_pred)
        self.assertEqual(per_class[0]["accuracy"], 0.5)
        self.assertTrue(np.isnan(per_class[5]["accuracy"]))
        self.assertEqual(most_confused_pairs(y_true, y_pred),
                         [("Speed limit 20", "Speed limit 30", 1)])
        with self.assertRaises(ValueError):
            compute_metrics([0], [0, 1])

    def test_append_row(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metrics.csv"
            path.write_text(",".join(METRICS_COLUMNS))      # header without trailing newline
            append_metrics_row(path, "cnn", "clean", "none", 0.9, 0.8, 10, 1.5, "abc")
            append_metrics_row(path, "hog_svm", "noise", "none", 0.6, 0.5, 20, 3.0, "abc")
            with path.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["model"] for r in rows], ["cnn", "hog_svm"])
            self.assertEqual(rows[0]["seed"], "42")
            with self.assertRaises(ValueError):
                append_metrics_row(path, "cnn", "clean", "none", 1.5, 0.8, 10, 1.5, "abc")


if __name__ == "__main__":
    unittest.main()
