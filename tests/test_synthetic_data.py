import json
import sys
import unittest
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA))
from make_synthetic_data import generate  # noqa: E402


class SyntheticDigits(unittest.TestCase):
    def setUp(self):
        self.df = generate(n_rows=1500, seed=1)

    def test_schema_matches_parameter_file(self):
        cols = json.loads((DATA / "synthetic_params.json").read_text())["pixel_columns"]
        self.assertEqual(list(self.df.columns), ["label"] + cols)
        self.assertEqual(len(cols), 45)

    def test_value_ranges(self):
        self.assertEqual(set(self.df["label"].unique()), set(range(10)))
        pixels = self.df.drop(columns="label")
        self.assertGreaterEqual(pixels.values.min(), 0)
        self.assertLessEqual(pixels.values.max(), 255)
        self.assertEqual(int(self.df.isna().sum().sum()), 0)

    def test_deterministic_for_a_seed(self):
        self.assertTrue(generate(n_rows=200, seed=7).equals(generate(n_rows=200, seed=7)))
        self.assertFalse(generate(n_rows=200, seed=7).equals(generate(n_rows=200, seed=8)))


if __name__ == "__main__":
    unittest.main()
