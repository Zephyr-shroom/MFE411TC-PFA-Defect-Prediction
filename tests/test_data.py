from __future__ import annotations

import unittest

import numpy as np

from pfa.config import (
    CONSTANT_COLUMNS,
    DEFAULT_DATA_PATH,
    REDUNDANT_COLUMNS,
    TARGET,
)
from pfa.data import prepare_dataset


@unittest.skipUnless(
    DEFAULT_DATA_PATH.exists(), "Authorized source CSV is not available."
)
class DataPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = prepare_dataset(DEFAULT_DATA_PATH)

    def test_source_shape_and_target(self) -> None:
        self.assertEqual(self.bundle.raw.shape, (2798, 24))
        self.assertEqual(set(self.bundle.raw[TARGET].unique()), {0, 1})

    def test_redundant_columns_are_removed(self) -> None:
        self.assertFalse(
            set(CONSTANT_COLUMNS + REDUNDANT_COLUMNS).intersection(
                self.bundle.features
            )
        )
        self.assertEqual(len(self.bundle.features), 19)

    def test_no_missing_cleaned_values(self) -> None:
        self.assertFalse(self.bundle.clean.isna().any().any())

    def test_group_ids_are_stable_and_complete(self) -> None:
        self.assertEqual(len(self.bundle.group_ids), len(self.bundle.clean))
        self.assertEqual(len(np.unique(self.bundle.group_ids)), 2556)

    def test_ordered_blocks_cover_everything(self) -> None:
        self.assertEqual(set(np.unique(self.bundle.ordered_blocks)), {0, 1, 2, 3, 4})
        self.assertEqual(
            int(np.bincount(self.bundle.ordered_blocks).sum()),
            len(self.bundle.clean),
        )


if __name__ == "__main__":
    unittest.main()
