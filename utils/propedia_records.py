"""Exact PDB/chain-pair lookup in the ProPedia v17 feature table."""

from __future__ import annotations

import csv
import copy
import math
from array import array
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from utils.model_artifacts import PROJECT_DIR, load_model_bundle


PROPEDIA_CSV_PATH = PROJECT_DIR / "propedia26_v17.csv"
KEY_COLUMNS = ("PDB_ID", "PEPTIDE_CHAIN", "PROTEIN_CHAIN")


class PropediaDatasetError(ValueError):
    """The local ProPedia table is unavailable or incompatible with the model."""


@dataclass(frozen=True)
class PropediaRecord:
    entry_id: str
    pdb_id: str
    peptide_chain: str
    protein_chain: str
    classification: str
    feature_values: array


def _pair_key(pdb_id: str, chain_a: str, chain_b: str) -> tuple[str, tuple[str, str]]:
    # PDB accession matching is case-insensitive; chain IDs remain case-sensitive.
    return pdb_id.strip().upper(), tuple(sorted((chain_a.strip(), chain_b.strip())))


@lru_cache(maxsize=2)
def _load_record_index(
    dataset_path: str,
    modified_ns: int,
    file_size: int,
    feature_columns: tuple[str, ...],
) -> dict[tuple[str, tuple[str, str]], tuple[PropediaRecord, ...]]:
    del modified_ns, file_size  # included in the cache key to invalidate changed files
    path = Path(dataset_path)
    index: dict[tuple[str, tuple[str, str]], list[PropediaRecord]] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=";")
            headers = set(reader.fieldnames or ())
            required = {*KEY_COLUMNS, "id", "CLASSIFICATION", *feature_columns}
            missing = sorted(required - headers)
            if missing:
                raise PropediaDatasetError(
                    "ProPedia CSV is missing required columns: " + ", ".join(missing)
                )

            for row_number, row in enumerate(reader, start=2):
                pdb_id = (row.get("PDB_ID") or "").strip()
                peptide_chain = (row.get("PEPTIDE_CHAIN") or "").strip()
                protein_chain = (row.get("PROTEIN_CHAIN") or "").strip()
                entry_id = (row.get("id") or "").strip()
                if not pdb_id or not peptide_chain or not protein_chain or not entry_id:
                    continue

                values = array("d")
                try:
                    for column in feature_columns:
                        raw_value = (row.get(column) or "").strip()
                        values.append(float(raw_value) if raw_value else math.nan)
                except (TypeError, ValueError) as exc:
                    raise PropediaDatasetError(
                        f"Non-numeric value in model feature column {column!r} at CSV row {row_number}."
                    ) from exc

                record = PropediaRecord(
                    entry_id=entry_id,
                    pdb_id=pdb_id,
                    peptide_chain=peptide_chain,
                    protein_chain=protein_chain,
                    classification=(row.get("CLASSIFICATION") or "").strip(),
                    feature_values=values,
                )
                key = _pair_key(pdb_id, peptide_chain, protein_chain)
                index.setdefault(key, []).append(record)
    except OSError as exc:
        raise PropediaDatasetError(
            f"Could not read {path.name}: {type(exc).__name__}."
        ) from exc

    return {key: tuple(records) for key, records in index.items()}


def _dataset_index(feature_columns: list[str]) -> dict[tuple[str, tuple[str, str]], tuple[PropediaRecord, ...]]:
    try:
        stat = PROPEDIA_CSV_PATH.stat()
    except OSError as exc:
        raise PropediaDatasetError(
            f"{PROPEDIA_CSV_PATH.name} is not available beside the Flask application."
        ) from exc
    return _load_record_index(
        str(PROPEDIA_CSV_PATH), stat.st_mtime_ns, stat.st_size, tuple(feature_columns)
    )


def predict_from_matching_record(analysis: dict[str, Any]) -> dict[str, Any]:
    """Predict only from a unique exact accession and uploaded chain-pair match."""
    bundle, bundle_error = load_model_bundle()
    if bundle is None:
        return {
            "status": "model_unavailable",
            "model_loaded": False,
            "prediction_available": False,
            "predicted_class": None,
            "message": bundle_error or "Saved model bundle could not be loaded.",
        }

    model = bundle["model"]
    imputer = bundle["imputer"]
    feature_columns = list(bundle["feature_columns"])
    pdb_id = str(analysis.get("pdb_id") or "").strip()
    chains = analysis.get("chains") or []
    chain_ids = {
        str(chain.get("chain_id", chain.get("display_id", ""))).strip()
        for chain in chains
    }
    if not pdb_id or pdb_id in {"?", ".", "UNKNOWN"}:
        return {
            "status": "no_pdb_id",
            "model_loaded": True,
            "prediction_available": False,
            "predicted_class": None,
            "message": "No PDB identifier was found in the uploaded structure header; an exact ProPedia match cannot be checked.",
        }
    if len(chain_ids) < 2:
        return {
            "status": "no_chain_pair",
            "method": "ProPedia exact-record Random Forest",
            "model_loaded": True,
            "prediction_available": False,
            "predicted_class": None,
            "message": f"No exact ProPedia record found: PDB {pdb_id} has fewer than two parsed protein chains.",
        }

    try:
        index = _dataset_index(feature_columns)
    except PropediaDatasetError as exc:
        return {
            "status": "dataset_unavailable",
            "model_loaded": True,
            "prediction_available": False,
            "predicted_class": None,
            "message": str(exc),
        }

    matching_records: dict[str, PropediaRecord] = {}
    for chain_a, chain_b in combinations(sorted(chain_ids), 2):
        for record in index.get(_pair_key(pdb_id, chain_a, chain_b), ()):
            matching_records[record.entry_id] = record

    if not matching_records:
        return {
            "status": "no_match",
            "method": "ProPedia exact-record Random Forest",
            "model_loaded": True,
            "prediction_available": False,
            "predicted_class": None,
            "pdb_id": pdb_id,
            "chain_ids": sorted(chain_ids),
            "message": (
                f"No exact ProPedia record matches PDB {pdb_id} and any uploaded chain pair "
                f"({', '.join(sorted(chain_ids))}). No prediction was made."
            ),
        }
    if len(matching_records) != 1:
        return {
            "status": "ambiguous_match",
            "model_loaded": True,
            "prediction_available": False,
            "predicted_class": None,
            "match_count": len(matching_records),
            "matching_record_ids": sorted(matching_records),
            "message": "More than one exact ProPedia chain-pair record matches this upload; prediction is withheld until the match is unambiguous.",
        }

    record = next(iter(matching_records.values()))
    raw_features = np.asarray(record.feature_values, dtype=np.float64).reshape(1, -1)
    if raw_features.shape != (1, len(feature_columns)):
        return {
            "status": "invalid_record",
            "model_loaded": True,
            "prediction_available": False,
            "predicted_class": None,
            "message": "The matching ProPedia row does not contain the expected 69 numerical features.",
        }

    imputed_feature_names = [
        name for name, value in zip(feature_columns, raw_features[0]) if not np.isfinite(value)
    ]
    try:
        imputed_features = np.asarray(imputer.transform(raw_features), dtype=np.float64)
        if imputed_features.shape != (1, len(feature_columns)) or not np.isfinite(imputed_features).all():
            raise ValueError("Imputer did not return a finite 69-feature row.")
        # The saved forest is configured for parallel workers. Running this
        # single-row lookup with a local shallow copy avoids changing the
        # bundle or spawning a Windows process pool for one prediction.
        inference_model = copy.copy(model)
        if hasattr(inference_model, "n_jobs"):
            inference_model.n_jobs = 1
        predicted_class = str(inference_model.predict(imputed_features)[0])
    except Exception as exc:
        return {
            "status": "prediction_error",
            "model_loaded": True,
            "prediction_available": False,
            "predicted_class": None,
            "record_id": record.entry_id,
            "message": f"Matched ProPedia features could not be processed by the saved model ({type(exc).__name__}).",
        }

    if predicted_class not in {str(value) for value in bundle["classes"]}:
        return {
            "status": "prediction_error",
            "model_loaded": True,
            "prediction_available": False,
            "predicted_class": None,
            "record_id": record.entry_id,
            "message": "The model returned a class that is not listed in the saved classes artifact.",
        }

    return {
        "status": "predicted_from_matching_record",
        "method": "ProPedia exact-record Random Forest",
        "model_loaded": True,
        "prediction_available": True,
        "predicted_class": predicted_class,
        "model_feature_count": len(feature_columns),
        "imputed_feature_names": imputed_feature_names,
        "record_source": "propedia26_v17.csv",
        "record_id": record.entry_id,
        "pdb_id": record.pdb_id,
        "peptide_chain_id": record.peptide_chain,
        "protein_chain_id": record.protein_chain,
        "dataset_classification": record.classification or None,
        "message": (
            f"Random Forest classification from exact ProPedia record {record.entry_id} "
            f"({len(feature_columns)} saved features; {len(imputed_feature_names)} missing CSV values processed by the saved imputer)."
        ),
    }
