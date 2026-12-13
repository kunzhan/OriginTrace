import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from layer_select.dataset import MMMUDataset, MMMUSample, score_prediction
from layer_select.metrics import compute_layer_statistics


class MetricTests(unittest.TestCase):
    def test_formula(self):
        baseline = pd.Series({"task_a": 0.8, "task_b": 0.6})
        bypass = pd.DataFrame(
            {
                "task_a": [0.6, 0.9],
                "task_b": [0.5, 0.6],
            },
            index=[0, 1],
        )
        performance_drop, statistics = compute_layer_statistics(
            baseline, bypass, epsilon=1e-8
        )
        np.testing.assert_allclose(performance_drop.loc[0].values, [0.2, 0.1])
        self.assertAlmostEqual(statistics.loc[0, "mu"], 0.15)
        self.assertAlmostEqual(statistics.loc[0, "sigma"], 0.05)
        self.assertAlmostEqual(statistics.loc[0, "r"], 1.0)
        expected = 0.15**2 / (0.15 + 0.05 + 1e-8)
        self.assertAlmostEqual(statistics.loc[0, "S_GRA"], expected)
        self.assertEqual(statistics.loc[0, "GRA_rank"], 1)
        self.assertEqual(statistics.loc[1, "S_GRA"], 0.0)

    def test_choice_scoring(self):
        sample = MMMUSample(
            index="1",
            task="Accounting",
            question="Q",
            hint="",
            options={"A": "one", "B": "two"},
            answer="B",
            image_values=(),
            image_paths=(),
        )
        parsed, correct = score_prediction(sample, "The answer is (B).")
        self.assertEqual(parsed, "B")
        self.assertTrue(correct)

    def test_validation_filter_and_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.tsv"
            frame = pd.DataFrame(
                [
                    {
                        "index": "dev_1",
                        "split": "dev",
                        "category": "A",
                        "l2-category": "A",
                        "question": "q",
                        "answer": "A",
                    },
                    {
                        "index": "val_1",
                        "split": "validation",
                        "category": "A",
                        "l2-category": "A",
                        "question": "q",
                        "answer": "A",
                    },
                    {
                        "index": "val_2",
                        "split": "validation",
                        "category": "B",
                        "l2-category": "B",
                        "question": "q",
                        "answer": "A",
                    },
                ]
            )
            frame.to_csv(path, sep="\t", index=False)
            dataset = MMMUDataset(path, split="validation")
            self.assertEqual(len(dataset.samples), 2)
            self.assertEqual(dataset.task_counts().to_dict(), {"A": 1, "B": 1})


if __name__ == "__main__":
    unittest.main()
