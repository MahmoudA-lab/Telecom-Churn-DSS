
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "src"))

from preprocessing import FEATURES, make_preprocessor
from final_evaluation import load_final_data
from knn_scratch import KNNFromScratch
from threshold_optimization import evaluate_threshold


class TestTelecomChurnProject(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        (
            cls.X_train,
            cls.X_test,
            cls.y_train,
            cls.y_test
        ) = load_final_data()

        cls.artifact = joblib.load(
            BASE_DIR / "models" / "final_model.joblib"
        )

        cls.pipeline = cls.artifact["pipeline"]
        cls.threshold = cls.artifact["threshold"]

    def test_dataset_split(self):
        self.assertEqual(self.X_train.shape, (2515, 11))
        self.assertEqual(self.X_test.shape, (635, 11))

    def test_no_group_overlap(self):
        train_groups = set(
            self.X_train.itertuples(index=False, name=None)
        )

        test_groups = set(
            self.X_test.itertuples(index=False, name=None)
        )

        self.assertTrue(
            train_groups.isdisjoint(test_groups)
        )

    def test_preprocessing(self):
        preprocessor = make_preprocessor(scale=True)

        transformed = preprocessor.fit_transform(
            self.X_train
        )

        self.assertEqual(transformed.shape, (2515, 13))
        self.assertTrue(np.isfinite(transformed).all())

    def test_missing_values(self):
        preprocessor = make_preprocessor(scale=True)
        preprocessor.fit(self.X_train)

        sample = self.X_train.head(3).copy().astype(float)

        sample.loc[
            sample.index[0], "seconds_of_use"
        ] = np.nan

        sample.loc[
            sample.index[1], "complains"
        ] = np.nan

        transformed = preprocessor.transform(sample)

        self.assertTrue(np.isfinite(transformed).all())

    def test_knn_from_scratch(self):
        X = np.array([
            [0, 0],
            [1, 1],
            [2, 1],
            [8, 8],
            [9, 9],
            [10, 9]
        ])

        y = np.array([0, 0, 0, 1, 1, 1])

        model = KNNFromScratch(k=3)
        model.fit(X, y)

        predictions = model.predict(
            np.array([[1, 2], [9, 8]])
        )

        np.testing.assert_array_equal(
            predictions,
            np.array([0, 1])
        )

    def test_decision_threshold(self):
        actual = np.array([0, 0, 1, 1])
        scores = np.array([0.10, 0.23, 0.22, 0.80])

        result = evaluate_threshold(actual, scores, 0.23)

        self.assertEqual(result["tn"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["cost"], 6)

    def test_model_loading(self):
        self.assertEqual(
            self.artifact["model_name"], "Random Forest"
        )

        self.assertAlmostEqual(self.threshold, 0.23)

        self.assertEqual(
            list(self.artifact["features"]),
            list(FEATURES)
        )

        self.assertEqual(
            self.pipeline.named_steps[
                "classifier"
            ].n_estimators,
            100
        )

    def test_low_risk_prediction(self):
        customer = pd.DataFrame([{
            "call_failure": 6,
            "subscription_length": 35,
            "charge_amount": 0,
            "seconds_of_use": 3015,
            "frequency_of_use": 54,
            "frequency_of_sms": 22,
            "distinct_called_numbers": 21,
            "age": 30,
            "customer_value": 231.44,
            "complains": 0,
            "tariff_plan": 1
        }])

        score = float(
            self.pipeline.predict_proba(
                customer[FEATURES]
            )[0, 1]
        )

        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 1)
        self.assertLess(score, self.threshold)

    def test_high_risk_prediction(self):
        customer = pd.DataFrame([{
            "call_failure": 15,
            "subscription_length": 30,
            "charge_amount": 0,
            "seconds_of_use": 200,
            "frequency_of_use": 5,
            "frequency_of_sms": 0,
            "distinct_called_numbers": 3,
            "age": 30,
            "customer_value": 10.0,
            "complains": 1,
            "tariff_plan": 1
        }])

        score = float(
            self.pipeline.predict_proba(
                customer[FEATURES]
            )[0, 1]
        )

        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 1)
        self.assertGreaterEqual(score, self.threshold)


if __name__ == "__main__":
    unittest.main(verbosity=2)
