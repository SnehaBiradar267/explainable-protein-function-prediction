from __future__ import annotations

from types import SimpleNamespace
import unittest

from utils.model_artifacts import (
    EXPECTED_FEATURE_COUNT,
    MODEL_BUNDLE_PATH,
    _validate_bundle_dict,
    feature_compatibility_report,
    load_model_bundle,
)


def _valid_fake_bundle() -> dict:
    columns = [f"f_{i}" for i in range(EXPECTED_FEATURE_COUNT)]
    classes = ["CLASS_A", "CLASS_B"]
    model = SimpleNamespace(
        n_features_in_=EXPECTED_FEATURE_COUNT,
        feature_names_in_=columns,
        classes_=classes,
    )
    imputer = SimpleNamespace(
        n_features_in_=EXPECTED_FEATURE_COUNT,
        feature_names_in_=columns,
    )
    return {
        "model": model,
        "imputer": imputer,
        "feature_columns": columns,
        "classes": classes,
    }


class ModelArtifactsTests(unittest.TestCase):
    def test_root_combined_bundle_loads_and_matches_69_feature_schema(self):
        self.assertEqual(MODEL_BUNDLE_PATH.name, "protein_classification_model.pkl")
        self.assertTrue(MODEL_BUNDLE_PATH.is_file())

        bundle, error = load_model_bundle()
        self.assertIsNone(error)
        self.assertIsInstance(bundle, dict)
        self.assertEqual(
            set(bundle.keys()),
            {"model", "imputer", "feature_columns", "classes"},
        )
        self.assertEqual(bundle["model"].n_features_in_, 69)
        self.assertEqual(bundle["imputer"].n_features_in_, 69)
        self.assertEqual(len(bundle["feature_columns"]), 69)
        self.assertEqual(len(set(bundle["feature_columns"])), 69)
        self.assertEqual(list(bundle["model"].classes_), list(bundle["classes"]))

    def test_compatibility_report_covers_all_69_features_and_withholds_prediction(self):
        report = feature_compatibility_report({"resolution": 2.0})
        self.assertTrue(report["model_loaded"])
        self.assertFalse(report["prediction_available"])
        self.assertEqual(report["verified_feature_count"], 0)
        self.assertEqual(report["expected_feature_count"], 69)
        self.assertEqual(len(report["missing_features"]), 69)
        self.assertEqual(report["structure_metadata_names"], ["RESOLUTION"])
        self.assertEqual(report["model_type"], "RandomForestClassifier")
        self.assertEqual(report["imputer_type"], "SimpleImputer")
        self.assertEqual(report["class_count"], 81)

        breakdown_features = [
            name
            for group in report["feature_breakdown"]
            for name in group["features"]
        ]
        self.assertEqual(len(breakdown_features), 69)
        self.assertEqual(set(breakdown_features), set(report["missing_features"]))
        self.assertEqual(len(report["feature_status"]), 69)
        self.assertEqual(
            [row["name"] for row in report["feature_status"]],
            report["missing_features"],
        )
        self.assertIsNone(report["predicted_class"])
        self.assertEqual(
            report["candidate_unverified_count"] + report["missing_count"],
            69,
        )

    def test_validate_bundle_rejects_invalid_structures(self):
        self.assertIsNone(_validate_bundle_dict(_valid_fake_bundle()))
        self.assertIn("dictionary", _validate_bundle_dict(["not", "a", "dict"]))

        missing_key = _valid_fake_bundle()
        del missing_key["imputer"]
        self.assertIn("missing", _validate_bundle_dict(missing_key))

        wrong_col_count = _valid_fake_bundle()
        wrong_col_count["feature_columns"] = wrong_col_count["feature_columns"][:-1]
        self.assertIn("69", _validate_bundle_dict(wrong_col_count))

        dup_cols = _valid_fake_bundle()
        dup_cols["feature_columns"][-1] = dup_cols["feature_columns"][0]
        self.assertIn("unique", _validate_bundle_dict(dup_cols))

        wrong_model_count = _valid_fake_bundle()
        wrong_model_count["model"].n_features_in_ = 68
        self.assertIn("Random Forest expects", _validate_bundle_dict(wrong_model_count))

        wrong_imputer_count = _valid_fake_bundle()
        wrong_imputer_count["imputer"].n_features_in_ = 68
        self.assertIn("Imputer expects", _validate_bundle_dict(wrong_imputer_count))

        wrong_order = _valid_fake_bundle()
        wrong_order["imputer"].feature_names_in_ = list(reversed(wrong_order["feature_columns"]))
        self.assertIn("order", _validate_bundle_dict(wrong_order))

        wrong_classes = _valid_fake_bundle()
        wrong_classes["classes"] = ["OTHER"]
        self.assertIn("classes", _validate_bundle_dict(wrong_classes))


if __name__ == "__main__":
    unittest.main()
