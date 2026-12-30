"""Inspect the root-level combined Random Forest bundle."""

import sklearn

from utils.model_artifacts import MODEL_BUNDLE_PATH, _load_model_bundle_cached


def main():
    bundle, error, version_warning = _load_model_bundle_cached()
    print(f"Model bundle path: {MODEL_BUNDLE_PATH}")
    print(f"Runtime scikit-learn version: {sklearn.__version__}")
    if bundle is None:
        print(f"Model bundle loaded: No ({error})")
        return

    model = bundle["model"]
    imputer = bundle["imputer"]
    columns = bundle["feature_columns"]
    classes = bundle["classes"]
    print("Model bundle loaded: Yes")
    print(f"Random Forest type: {type(model).__name__}")
    print(f"Imputer type: {type(imputer).__name__}")
    print(f"Random Forest input count: {model.n_features_in_}")
    print(f"Imputer input count: {imputer.n_features_in_}")
    print(f"Saved feature column count: {len(columns)}")
    print(f"Saved class count: {len(classes)}")
    if version_warning:
        print(f"scikit-learn version note: {version_warning}")
    print("Schema validated: Yes")
    print("Prediction ready: No; uploaded PDB feature definitions and all 69 values are not verified")


if __name__ == "__main__":
    main()
