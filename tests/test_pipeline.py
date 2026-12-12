import unittest
import pandas as pd
import numpy as np
from src.pipeline import clean_pipeline, P, Q, T

class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.raw_data = pd.DataFrame({
            "Transaction ID": ["TXN_0000001", "TXN_0000002", "TXN_0000003"],
            "Customer ID": ["CUST_01", "CUST_02", "CUST_03"],
            "Category": ["Patisserie", "Patisserie", "Beverages"],
            "Item": [np.nan, "Item_10_PAT", "Item_16_BEV"],
            P: [np.nan, 20.0, 10.0],
            Q: [10.0, np.nan, 2.0],
            T: [200.0, 200.0, np.nan],
            "Discount Applied": ["true", "false", np.nan],
            "Transaction Date": ["2024-04-08", "2023-07-23", "2022-10-05"]
        })

    def test_pipeline_cleaning(self):
        cleaned = clean_pipeline(self.raw_data)
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaned.loc[0, P], 20.0)
        self.assertEqual(cleaned.loc[1, Q], 10.0)
        self.assertEqual(cleaned.loc[2, T], 20.0)
        self.assertEqual(cleaned.loc[0, "Item"], "Item_10_PAT")

if __name__ == "__main__":
    unittest.main()
