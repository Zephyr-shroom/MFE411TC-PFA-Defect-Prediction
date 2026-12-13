from __future__ import annotations

import unittest

import numpy as np

from pfa.config import DEFAULT_DATA_PATH
from pfa.data import prepare_dataset
from pfa.modeling import (
    build_model_specs,
    grouped_holdout_indices,
    prediction_metrics,
)


@unittest.skipUnless(
    DEFAULT_DATA_PATH.exists(), "Authorized source CSV is not available."
)
class ModelingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = prepare_dataset(DEFAULT_DATA_PATH)

    def test_prediction_metrics_are_bounded(self) -> None:
        targets = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.9, 0.8])
        metrics = prediction_metrics(targets, probabilities)
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0)
        self.assertGreaterEqual(metrics["brier"], 0.0)
        self.assertLessEqual(metrics["brier"], 1.0)

    def test_model_ladder_contains_expected_members(self) -> None:
        specs = build_model_specs(self.bundle)
        self.assertEqual(len(specs), 6)
        self.assertIn("dummy_prior", {spec.name for spec in specs})
        self.assertIn("logit_cf2b", {spec.name for spec in specs})
        self.assertIn("random_forest_no_grinding", {spec.name for spec in specs})

    def test_grouped_holdout_partitions_all_records(self) -> None:
        frame = self.bundle.clean
        development, holdout = grouped_holdout_indices(frame, self.bundle.group_ids)
        self.assertEqual(len(np.unique(np.concatenate([development, holdout]))), len(frame))
        self.assertEqual(set(development).intersection(set(holdout)), set())


if __name__ == "__main__":
    unittest.main()
