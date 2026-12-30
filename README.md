# Protein Function Prediction Using Machine Learning

A local Flask application with two sections: **Protein Function Classification** and **About Research**.

The classification page parses `.pdb`, `.ent`, `.cif`, and `.mmcif` uploads in memory (10 MB limit) and displays sequence and structure information. For classification, it searches `propedia26_v17.csv` for one exact PDB accession and uploaded chain-pair record. When exactly one record matches, its 69 feature values are read in the saved order and passed through the imputer and Random Forest stored in `protein_classification_model.pkl`. The result is labeled as a ProPedia exact-record prediction. No match or an ambiguous match produces no prediction.

The existing PDB parser reports chain sequences and composition, molecular weight, isoelectric point, GRAVY, instability index, aromaticity, resolution when present, coordinates, and structure metadata. These measurements are not substituted into the ProPedia feature schema. The original feature-generation source is not present, so this application only predicts for an exact record already represented by its saved feature row in the ProPedia CSV; it does not claim to generate training-compatible features for new structures.

Run the artifact/schema diagnostic with:

```powershell
python check_model.py
```

## Setup

Use Python 3.11–3.13 and the project requirements.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

On Windows, `python app.py` starts the local Flask development server at <http://127.0.0.1:5000>. Debug mode is for local development only.

The charts use Chart.js and the 3D viewer uses 3Dmol.js from public CDNs; those browser resources require internet access. Structure parsing and model bundle validation run locally.

## Tests

```powershell
python -m unittest discover -s tests -v
```
