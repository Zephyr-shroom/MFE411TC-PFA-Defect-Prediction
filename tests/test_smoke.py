from __future__ import annotations

import unittest

import numpy as np

from pfa.modeling import prediction_metrics


class MetricContractTests(unittest.TestCase):
    def test_perfect_classification_metrics(self) -> None:
        targets = np.array([0, 0, 1, 1])
        probabilities = np.array([0.05, 0.20, 0.80, 0.95])
        metrics = prediction_metrics(targets, probabilities, threshold=0.5)
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)

    def test_metrics_remain_bounded_for_weak_predictions(self) -> None:
        targets = np.array([0, 1, 0, 1])
        probabilities = np.array([0.45, 0.55, 0.55, 0.45])
        metrics = prediction_metrics(targets, probabilities, threshold=0.5)
        for name in ("precision", "recall", "f1", "roc_auc", "pr_auc", "brier"):
            self.assertGreaterEqual(metrics[name], 0.0, name)
            self.assertLessEqual(metrics[name], 1.0, name)


if __name__ == "__main__":
    unittest.main()