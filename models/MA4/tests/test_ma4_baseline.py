import unittest

import numpy as np
import pandas as pd

from models.MA4.ma4 import predict_ma4, score_ma4

class MA4Test(unittest.TestCase):
    def test_uses_exactly_four_prior_weeks_per_sku(self):
        weeks = pd.date_range("2025-01-06", periods=7, freq="W-MON")
        panel = pd.DataFrame({
            "SKU_ID": ["A"] * 7 + ["B"] * 7,
            "WeekStart": list(weeks) * 2,
            "WeeklyQuantity": [0, 4, 8, 12, 100, np.nan, 200] + [20] * 7,
            "split": (["train"] * 4 + ["validation"] + ["test"] * 2) * 2,
        })
        forecasts = predict_ma4(panel.sample(frac=1, random_state=317))
        a = forecasts.loc[forecasts.SKU_ID.eq("A")].reset_index(drop=True)
        b = forecasts.loc[forecasts.SKU_ID.eq("B")].reset_index(drop=True)
        self.assertTrue(a.y_pred.iloc[:4].isna().all())
        self.assertEqual(a.y_pred.iloc[4], 6)
        self.assertEqual(a.y_pred.iloc[5], 31)
        self.assertTrue(pd.isna(a.y_pred.iloc[6]))
        self.assertEqual(b.y_pred.iloc[4], 20)

    def test_scores_only_known_labels_and_available_predictions(self):
        rows = pd.DataFrame({
            "WeeklyQuantity": [0, 0, 20, np.nan],
            "y_pred": [2, 0, np.nan, 100],
        })
        result = score_ma4(rows)
        self.assertEqual(result["scored_rows"], 2)
        self.assertEqual(result["mae"], 1)
        self.assertAlmostEqual(result["rmse"], np.sqrt(2))
        self.assertIsNone(result["wape_pct"])


if __name__ == "__main__":
    unittest.main()
