"""Unit tests for the main module.

Currently covers the least-squares selection of the best ideal function
(:meth:`main.Load_file_ideal.best_match`).
"""

import unittest
from main import Load_file_ideal


class TestBestMatch(unittest.TestCase):
    """Tests for :meth:`main.Load_file_ideal.best_match`."""

    def test_column_matches_itself(self):
        """An ideal column passed as a training series must match itself.

        When column ``y1`` of the ideal table is passed to
        ``best_match``, the returned best ideal function must be ``y1``
        and the maximum deviation must be exactly 0.
        """
        # ideal.csv lives in the same folder as main.py
        ideal = Load_file_ideal("ideal.csv")

        # Use column y1 as the training series:
        # the best matching ideal column must be y1 itself
        # and the maximum deviation must be 0.
        train_series = ideal.df["y1"]
        best_idx, max_dev = ideal.best_match(train_series)

        self.assertEqual(best_idx, 1)
        self.assertEqual(max_dev, 0)


if __name__ == "__main__":
    unittest.main()
