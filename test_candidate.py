"""Regression checks for the Phase 3 candidate and Streamlit flows."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from app import format_churn_probability
from candidate import (
    FEATURES, customer_frame, load_candidate, log_odds_contributions, predict_candidate,
)


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.metadata = load_candidate()

    def profile(self, **changes):
        return dict(tenure_months=18, monthly_charges=1050.0, support_calls=3,
                    contract="Month-to-month") | changes

    def test_schema_validation_and_ranges(self):
        row, warnings = customer_frame(self.profile(), self.metadata)
        self.assertEqual(tuple(row.columns), FEATURES)
        self.assertEqual(list(row.dtypes.astype(str))[:3], ["int64", "float64", "int64"])
        self.assertFalse(warnings)
        _, warnings = customer_frame(self.profile(support_calls=20), self.metadata)
        self.assertIn("training range", warnings[0])
        for changes in ({"contract": "Unknown"}, {"tenure_months": True},
                        {"support_calls": 2.5}, {"monthly_charges": float("nan")},
                        {"customer_id": 4}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                customer_frame(self.profile(**changes), self.metadata)

    def test_preprocessing_and_log_odds(self):
        model = self.model
        base = model.calibrated_classifiers_[0].estimator
        totals = []
        for category in self.metadata["contract_categories"]:
            row, _ = customer_frame(self.profile(contract=category), self.metadata)
            transformed = base["preprocess"].transform(row)[0]
            self.assertEqual(transformed[3:].sum(), 1)
            intercept, terms = log_odds_contributions(model, row)
            self.assertAlmostEqual(intercept + sum(terms.values()), base.decision_function(row)[0])
            totals.append(terms["contract"])
            probability, flag = predict_candidate(model, self.metadata, row)
            self.assertTrue(0 <= probability <= 1)
            self.assertEqual(flag, probability >= 0.38)
        self.assertNotAlmostEqual(*totals)

    def test_threshold_boundary_and_reversed_classes(self):
        mock = Mock(classes_=np.array([1, 0]))
        for value, expected in ((0.3799, False), (0.38, True), (0.3801, True)):
            mock.predict_proba.return_value = np.array([[value, 1 - value]])
            self.assertEqual(predict_candidate(mock, self.metadata, None), (value, expected))

    def test_probability_display_boundaries(self):
        for value, expected in (
            (0, "0.0%"), (0.0002, "<0.1%"), (0.001, "0.1%"),
            (0.7553364691949294, "75.5%"), (0.999, "99.9%"),
            (0.99994, ">99.9%"), (1, "100.0%"),
        ):
            with self.subTest(value=value):
                self.assertEqual(format_churn_probability(value), expected)

    def test_artifact_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaises(FileNotFoundError):
                load_candidate(path)
            (path / "metadata.json").write_text('{"features":[]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema"):
                load_candidate(path)

    def test_streamlit_flow(self):
        app = AppTest.from_file("app.py").run()
        for page in ("Data Analytics", "Model Performance", "About", "Customer Prediction"):
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception)
            if page == "Model Performance":
                self.assertTrue(any("Uncalibrated historical test" in x.value for x in app.subheader))
        self.assertEqual(app.selectbox[0].options, self.metadata["contract_categories"])
        app.selectbox[0].set_value("One year")
        app.number_input[2].set_value(20)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("training range" in item.value for item in app.warning))
        self.assertEqual([m.label for m in app.metric], ["Estimated Churn Probability"])
        self.assertTrue(any(item.value == "Likely to Churn" for item in app.error))
        self.assertTrue(any("underlying model" in x.value for x in app.subheader))
        for widget, value in zip(app.number_input, (60, 400.0, 0), strict=True):
            widget.set_value(value)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "<0.1%")
        self.assertTrue(any(item.value == "Likely to Stay" for item in app.success))

    def test_streamlit_missing_candidate(self):
        from streamlit import cache_resource

        cache_resource.clear()
        with patch("candidate.load_candidate", side_effect=FileNotFoundError("candidate missing")):
            app = AppTest.from_file("app.py").run()
            app.sidebar.radio[0].set_value("Customer Prediction").run()
            self.assertFalse(app.exception)
            self.assertIn("candidate missing", app.error[0].value)
        cache_resource.clear()


if __name__ == "__main__":
    unittest.main()
