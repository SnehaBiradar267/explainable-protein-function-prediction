"""Loading and compatibility reporting for the saved Random Forest bundle."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
import logging
import warnings

import joblib
import sklearn


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_BUNDLE_PATH = PROJECT_DIR / "protein_classification_model.pkl"
EXPECTED_FEATURE_COUNT = 69

# Categorization of the 69 ProPedia Random Forest columns.
PROPREDIA_SCORE_FEATURES = ("AAP", "ABP", "ACP", "AIP", "QSP", "SBP")
SIZE_FEATURES = ("PEPTIDE_SIZE", "PROTEIN_SIZE")
HEADER_METADATA_FEATURES = ("RESOLUTION",)

ASA_BSA_FEATURES = (
    "ASA_Complex",
    "ASA_Peptide",
    "ASA_Protein",
    "BPP%",
    "BPepA",
    "BProA",
    "BSA",
)

CONTACT_AND_NIS_FEATURES = (
    "No. of apolar-apolar contacts",
    "No. of apolar-polar contacts",
    "No. of charged-apolar contacts",
    "No. of charged-charged contacts",
    "No. of charged-polar contacts",
    "No. of intermolecular contacts",
    "No. of polar-polar contacts",
    "Percentage of apolar NIS residues",
    "Percentage of charged NIS residues",
)

AFFINITY_PREDICTOR_FEATURES = (
    "Predicted binding affinity (kcal.mol-1)",
    "Predicted dissociation constant (M) at 25.0˚C",
)

PARTNER_DESCRIPTOR_MATCHABLE_CANDIDATES = (
    "peptide_GRAVY",
    "peptide_InstabilityIndex",
    "peptide_MW",
    "peptide_pI",
    "protein_GRAVY",
    "protein_InstabilityIndex",
    "protein_MW",
    "protein_pI",
)

PARTNER_DESCRIPTOR_UNVERIFIED_COUNTS = (
    "peptide_NegativeResidues",
    "peptide_PositiveResidues",
    "peptide_TotalAtoms",
    "protein_NegativeResidues",
    "protein_PositiveResidues",
    "protein_TotalAtoms",
)

PARTNER_DESCRIPTOR_NOT_COMPUTED = (
    "peptide_AliphaticIndex",
    "peptide_ExtCoeff_Disulfide",
    "peptide_ExtCoeff_NoDisulfide",
    "peptide_HydrophobicPercent",
    "protein_AliphaticIndex",
    "protein_ExtCoeff_Disulfide",
    "protein_ExtCoeff_NoDisulfide",
    "protein_HydrophobicPercent",
)

PISA_FEATURES = (
    "PISA_area",
    "PISA_solv_en",
    "PISA_pvalue",
    "PISA_n_hbonds",
    "PISA_n_saltbridges",
    "PISA_nres_1",
    "PISA_natoms_1",
    "PISA_area_1",
    "PISA_solv_en_1",
    "PISA_nres_2",
    "PISA_natoms_2",
    "PISA_area_2",
    "PISA_solv_en_2",
    "PISA_diss_energy",
    "PISA_entropy",
    "PISA_int_energy",
    "PISA_asa",
    "PISA_bsa",
    "PISA_diss_area",
    "PISA_CSS",
)


def _validate_bundle_dict(bundle: Any) -> str | None:
    if not isinstance(bundle, dict):
        return "Model bundle must be a dictionary."

    model = bundle.get("model")
    imputer = bundle.get("imputer")
    columns = bundle.get("feature_columns")
    classes = bundle.get("classes")

    if model is None or imputer is None or columns is None or classes is None:
        return (
            "Model bundle is missing model, imputer, "
            "feature_columns, or classes."
        )

    if not isinstance(columns, (list, tuple)) or len(columns) != EXPECTED_FEATURE_COUNT:
        return (
            f"Saved feature_columns must contain exactly "
            f"{EXPECTED_FEATURE_COUNT} entries."
        )

    if len(set(columns)) != EXPECTED_FEATURE_COUNT:
        return "Saved feature_columns must contain unique feature names."

    model_count = getattr(model, "n_features_in_", None)
    imputer_count = getattr(imputer, "n_features_in_", None)

    if model_count != EXPECTED_FEATURE_COUNT:
        return (
            f"Random Forest expects {model_count!r} inputs; "
            f"expected {EXPECTED_FEATURE_COUNT}."
        )

    if imputer_count != EXPECTED_FEATURE_COUNT:
        return (
            f"Imputer expects {imputer_count!r} inputs; "
            f"expected {EXPECTED_FEATURE_COUNT}."
        )

    imputer_names = getattr(imputer, "feature_names_in_", None)

    if imputer_names is not None and list(imputer_names) != list(columns):
        return "Imputer feature names or order do not match feature_columns."

    model_names = getattr(model, "feature_names_in_", None)

    if model_names is not None and list(model_names) != list(columns):
        return "Random Forest feature names or order do not match feature_columns."

    model_classes = getattr(model, "classes_", None)

    if model_classes is not None and list(model_classes) != list(classes):
        return "Saved classes do not match the Random Forest classes."

    return None


@lru_cache(maxsize=1)
def _load_model_bundle_cached() -> tuple[
    dict[str, Any] | None,
    str | None,
    str | None
]:
    """Load and validate the root-level bundle and record any sklearn version warning."""

    if not MODEL_BUNDLE_PATH.is_file():
        logging.error(
            "Model bundle file not found: %s",
            MODEL_BUNDLE_PATH
        )
        return None, (
            f"Model bundle not found: {MODEL_BUNDLE_PATH.name}."
        ), None

    version_warning: str | None = None

    try:
        logging.info(
            "Loading model bundle from: %s",
            MODEL_BUNDLE_PATH
        )

        logging.info(
            "Model file exists. File size: %s bytes",
            MODEL_BUNDLE_PATH.stat().st_size
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = joblib.load(MODEL_BUNDLE_PATH)

        logging.info(
            "Model bundle loaded successfully. Bundle type: %s",
            type(bundle).__name__
        )

        if isinstance(bundle, dict):
            logging.info(
                "Model bundle keys: %s",
                list(bundle.keys())
            )

        for warning in caught:
            warning_text = str(warning.message)

            if (
                "InconsistentVersionWarning"
                in type(warning.category).__name__
                or "Trying to unpickle estimator" in warning_text
            ):
                version_warning = warning_text
                warnings.warn(
                    warning.message,
                    warning.category,
                    stacklevel=2
                )

    except Exception as exc:
        logging.exception(
            "Failed to load model bundle from %s",
            MODEL_BUNDLE_PATH
        )

        return None, (
            f"Model bundle could not be loaded "
            f"({type(exc).__name__}: {exc})."
        ), None

    error = _validate_bundle_dict(bundle)

    if error is not None:
        logging.error(
            "Model bundle validation failed: %s",
            error
        )
        return None, error, version_warning

    logging.info(
        "Model bundle loaded and validated successfully."
    )

    return bundle, None, version_warning


def load_model_bundle() -> tuple[dict[str, Any] | None, str | None]:
    """Load and validate the root-level bundle without predicting."""

    bundle, error, _version_warning = _load_model_bundle_cached()

    return bundle, error


def _feature_breakdown(columns: list[str], analysis: dict) -> list[dict[str, Any]]:
    col_set = set(columns)
    resolution_present = analysis.get("resolution") is not None

    groups = [
        (
            "Header metadata",
            HEADER_METADATA_FEATURES,
            (
                "Extracted from PDB/mmCIF header when present, "
                "but training resolution conventions are unverified."
                if resolution_present
                else "Absent from this uploaded structure header."
            ),
        ),
        (
            "Partner chain lengths (role unverified)",
            SIZE_FEATURES,
            (
                "pdb_analysis.py computes per-chain sequence_length, "
                "but does not identify protein vs peptide partners."
            ),
        ),
        (
            "Per-chain ProtParam descriptors (partner role unverified)",
            PARTNER_DESCRIPTOR_MATCHABLE_CANDIDATES,
            (
                "pdb_analysis.py computes per-chain GRAVY, instability "
                "index, MW, and pI, but cannot assign protein vs peptide "
                "roles or verify exact training formulas."
            ),
        ),
        (
            "Residue and atom counts (conventions unverified)",
            PARTNER_DESCRIPTOR_UNVERIFIED_COUNTS,
            (
                "pdb_analysis.py reports observed PDB atom counts and "
                "amino-acid counts, not verified charged-residue rules "
                "(e.g., His) or theoretical hydrogen-included atom counts."
            ),
        ),
        (
            "Sequence descriptors not computed",
            PARTNER_DESCRIPTOR_NOT_COMPUTED,
            (
                "Aliphatic index, extinction coefficients "
                "(with/without disulfides), and hydrophobic percentage "
                "are not calculated by pdb_analysis.py."
            ),
        ),
        (
            "ProPedia propensity/property scores (definitions unavailable)",
            PROPREDIA_SCORE_FEATURES,
            (
                "Exact training definitions, scales, and generation code "
                "for AAP, ABP, ACP, AIP, QSP, and SBP are not present "
                "in this repository."
            ),
        ),
        (
            "Solvent-accessible and buried surface areas (not computed)",
            ASA_BSA_FEATURES,
            (
                "Requires validated complex/unbound ASA and BSA "
                "calculations (e.g., FreeSASA/NACCESS) matching "
                "training conventions."
            ),
        ),
        (
            "Intermolecular contacts and NIS percentages (not computed)",
            CONTACT_AND_NIS_FEATURES,
            (
                "Requires distance-cutoff contact classification and "
                "non-interacting surface residue calculation matching "
                "the training pipeline."
            ),
        ),
        (
            "Binding affinity and Kd predictor outputs (not computed)",
            AFFINITY_PREDICTOR_FEATURES,
            (
                "Requires the named external binding-affinity and "
                "dissociation-constant predictor used to build "
                "the training dataset."
            ),
        ),
        (
            "PISA interface analysis (not computed)",
            PISA_FEATURES,
            (
                "Requires CCP4/EBI PISA interface analysis for the "
                "defined protein-peptide complex."
            ),
        ),
    ]

    result = []
    covered: set[str] = set()

    for label, members, reason in groups:
        present_in_schema = [
            name for name in members if name in col_set
        ]

        if not present_in_schema:
            continue

        covered.update(present_in_schema)

        result.append(
            {
                "category": label,
                "count": len(present_in_schema),
                "features": present_in_schema,
                "reason": reason,
            }
        )

    uncategorized = [
        name for name in columns if name not in covered
    ]

    if uncategorized:
        result.append(
            {
                "category": "Other unverified features",
                "count": len(uncategorized),
                "features": uncategorized,
                "reason": (
                    "Exact training definition is not verified "
                    "in this repository."
                ),
            }
        )

    return result


def _feature_status_rows(
    columns: list[str],
    analysis: dict
) -> list[dict[str, Any]]:
    """Return an ordered status row for all 69 model features without fabricating values."""

    complex_info = analysis.get("complex_analysis") or {}
    protein = complex_info.get("protein_chain") or None
    peptide = complex_info.get("peptide_chain") or None
    resolution = analysis.get("resolution")

    candidate_values: dict[str, tuple[Any, str]] = {}

    if resolution is not None:
        candidate_values["RESOLUTION"] = (
            resolution,
            (
                "Header metadata extracted from PDB/mmCIF; "
                "training convention/fallback unverified."
            ),
        )

    if protein is not None:
        candidate_values["PROTEIN_SIZE"] = (
            protein.get("sequence_length"),
            (
                f"Candidate protein chain {protein.get('chain_id')} "
                "length; partner role and training convention unverified."
            ),
        )

        for col, key in (
            ("protein_MW", "molecular_weight_da"),
            ("protein_pI", "isoelectric_point"),
            ("protein_GRAVY", "gravy"),
            ("protein_InstabilityIndex", "instability_index"),
        ):
            if protein.get(key) is not None:
                candidate_values[col] = (
                    round(float(protein[key]), 4),
                    (
                        f"Biopython ProtParam value for candidate protein "
                        f"chain {protein.get('chain_id')}; training "
                        "formula/unit convention unverified."
                    ),
                )

    if peptide is not None:
        candidate_values["PEPTIDE_SIZE"] = (
            peptide.get("sequence_length"),
            (
                f"Candidate peptide chain {peptide.get('chain_id')} "
                "length; partner role and training convention unverified."
            ),
        )

        for col, key in (
            ("peptide_MW", "molecular_weight_da"),
            ("peptide_pI", "isoelectric_point"),
            ("peptide_GRAVY", "gravy"),
            ("peptide_InstabilityIndex", "instability_index"),
        ):
            if peptide.get(key) is not None:
                candidate_values[col] = (
                    round(float(peptide[key]), 4),
                    (
                        f"Biopython ProtParam value for candidate peptide "
                        f"chain {peptide.get('chain_id')}; training "
                        "formula/unit convention unverified."
                    ),
                )

    rows: list[dict[str, Any]] = []

    for index, name in enumerate(columns, start=1):
        if name in candidate_values:
            value, reason = candidate_values[name]

            rows.append(
                {
                    "index": index,
                    "name": name,
                    "status": "candidate_unverified",
                    "candidate_value": value,
                    "reason": reason,
                }
            )
            continue

        if name in PISA_FEATURES:
            reason = (
                "Not calculated: requires CCP4/EBI PISA interface analysis."
            )

        elif name in ASA_BSA_FEATURES:
            reason = (
                "Not calculated: requires FreeSASA/NACCESS ASA & BSA "
                "pipeline matching training."
            )

        elif name in CONTACT_AND_NIS_FEATURES:
            reason = (
                "Not calculated: requires verified distance-cutoff "
                "contact classification and NIS calculation."
            )

        elif name in AFFINITY_PREDICTOR_FEATURES:
            reason = (
                "Not calculated: requires the named binding-affinity / "
                "Kd predictor at 25.0˚C used in training."
            )

        elif name in PROPREDIA_SCORE_FEATURES:
            reason = (
                "Not calculated: exact ProPedia feature definition "
                "and generation code are absent."
            )

        elif name in PARTNER_DESCRIPTOR_UNVERIFIED_COUNTS:
            reason = (
                "Not verified: requires training charged-residue rules "
                "(e.g., His) or theoretical H-included atom counts."
            )

        elif name in PARTNER_DESCRIPTOR_NOT_COMPUTED:
            reason = (
                "Not calculated by pdb_analysis.py "
                "(AliphaticIndex, ExtCoeff_*, HydrophobicPercent)."
            )

        elif (
            name in SIZE_FEATURES
            or name in PARTNER_DESCRIPTOR_MATCHABLE_CANDIDATES
        ):
            reason = (
                "Missing partner assignment: upload a protein–peptide "
                "complex with at least two chains."
            )

        elif name in HEADER_METADATA_FEATURES:
            reason = "Absent from uploaded PDB/mmCIF header."

        else:
            reason = (
                "Exact training definition is not verified "
                "in this repository."
            )

        rows.append(
            {
                "index": index,
                "name": name,
                "status": "missing",
                "candidate_value": None,
                "reason": reason,
            }
        )

    return rows


def feature_compatibility_report(analysis: dict) -> dict[str, Any]:
    """Describe what is missing; never impute or infer biological features."""

    bundle, load_error, version_warning = _load_model_bundle_cached()

    if bundle is None:
        return {
            "model_loaded": False,
            "model_path": MODEL_BUNDLE_PATH.name,
            "model_error": load_error,
            "expected_feature_count": EXPECTED_FEATURE_COUNT,
            "verified_feature_count": 0,
            "missing_features": [],
            "prediction_available": False,
            "sklearn_runtime_version": sklearn.__version__,
            "sklearn_version_warning": version_warning,
            "message": (
                "Prediction is withheld because the saved Random Forest "
                "bundle did not pass validation."
            ),
        }

    model = bundle["model"]
    imputer = bundle["imputer"]
    columns = list(bundle["feature_columns"])
    classes = list(bundle["classes"])

    # analyze_structure does not produce the trained interaction feature vector.
    # RESOLUTION and partner ProtParam descriptors are reported as unverified
    # candidates only and are NEVER passed to the imputer or Random Forest.

    direct_metadata = (
        {"RESOLUTION"}
        if analysis.get("resolution") is not None
        else set()
    )

    status_rows = _feature_status_rows(columns, analysis)

    candidate_count = sum(
        1 for row in status_rows
        if row["status"] == "candidate_unverified"
    )

    missing_count = sum(
        1 for row in status_rows
        if row["status"] == "missing"
    )

    complex_info = analysis.get("complex_analysis") or {}
    is_complex = bool(complex_info.get("is_complex"))

    explanation = (
        (
            "Prediction is withheld because the original training notebook "
            "(and its exact 69-feature generation pipeline) is not present "
            "in this repository, and the required structural-biology tools "
            "(FreeSASA/NACCESS, CCP4/EBI PISA, and the training "
            "binding-affinity/Kd predictor) are not installed. "
            "No values were fabricated, estimated, or imputed for "
            "the Random Forest."
        )
        if is_complex
        else (
            "Prediction is withheld because this upload does not contain "
            "two distinct chains for a protein–peptide complex, and the "
            "original training notebook and required interface/PISA/"
            "affinity tools are not available in this environment."
        )
    )

    return {
        "model_loaded": True,
        "model_path": MODEL_BUNDLE_PATH.name,
        "model_type": type(model).__name__,
        "imputer_type": type(imputer).__name__,
        "model_feature_count": int(model.n_features_in_),
        "imputer_feature_count": int(imputer.n_features_in_),
        "expected_feature_count": len(columns),
        "class_count": len(classes),
        "verified_feature_count": 0,
        "candidate_unverified_count": candidate_count,
        "missing_count": missing_count,
        "structure_metadata_names": sorted(direct_metadata),
        "sklearn_runtime_version": sklearn.__version__,
        "sklearn_version_warning": version_warning,
        "pdb_analysis_calculates": [
            (
                "Protein–peptide chain identification "
                "(length-based candidate or user-selected; "
                "never assumes chain A is protein)"
            ),
            "Per-chain amino-acid sequence and composition",
            (
                "Per-chain molecular weight, isoelectric point, GRAVY, "
                "instability index, and aromaticity"
            ),
            (
                "Structure resolution when it is present in the "
                "PDB/mmCIF header"
            ),
            (
                "Residue/atom counts, observed inter-chain heavy-atom "
                "minimum distance, alpha-carbon coordinates, "
                "B-factors, and occupancies"
            ),
        ],
        "feature_breakdown": _feature_breakdown(columns, analysis),
        "feature_status": status_rows,
        "missing_features": columns,
        "prediction_available": False,
        "predicted_class": None,
        "short_message": (
            "Prediction withheld: this model requires 69 verified "
            "features from the original training pipeline (including "
            "surface-area, contact, PISA, and binding-affinity values), "
            "which cannot be extracted from the uploaded PDB alone "
            "with the available files."
        ),
        "prediction_explanation": explanation,
        "message": (
            "The Random Forest bundle and its 69-column schema loaded "
            "successfully from the project root. "
            f"Candidate unverified values from this structure: "
            f"{candidate_count}/69; missing: {missing_count}/69; "
            "verified training-compatible values: 0/69. "
            "Predictions remain withheld."
        ),
        "additional_requirements": [
            (
                "Original training notebook (.ipynb) or feature-generation "
                "script confirming exact formulas, units, contact cutoffs, "
                "and preprocessing conventions"
            ),
            (
                "Confirmed protein and peptide partner identification "
                "matching the training records"
            ),
            (
                "FreeSASA/NACCESS (or matching ASA/BSA pipeline), "
                "intermolecular contact classifier, NIS calculator, "
                "and CCP4/EBI PISA"
            ),
            (
                "The named binding-affinity and dissociation-constant "
                "predictor used in training (at 25.0˚C)"
            ),
            (
                "Exact definitions for AAP, ABP, ACP, AIP, QSP, SBP, "
                "AliphaticIndex, ExtCoeff_*, HydrophobicPercent, "
                "charged-residue rules, and theoretical atom counts"
            ),
        ],
    }