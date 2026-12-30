from __future__ import annotations

import logging
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request, url_for

from config import Config
from utils.pdb_analysis import (
    PDBAnalysisError,
    SUPPORTED_STRUCTURE_SUFFIXES,
    analyze_structure,
)
from utils.propedia_records import predict_from_matching_record


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)
    @app.get("/")
    def home():
        return redirect(url_for("analysis"))

    @app.get("/analysis")
    def analysis():
        return render_template("analysis.html")

    @app.get("/pdb-analysis")
    def pdb_analysis():
        return redirect(url_for("analysis"))

    @app.get("/about")
    def about():
        return render_template("about.html")

    @app.post("/api/pdb/analyze")
    def analyze_pdb_upload():
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return jsonify({"error": "Choose a protein structure file to analyze."}), 400
        filename = uploaded.filename.replace("\\", "/").rsplit("/", 1)[-1]
        if Path(filename).suffix.lower() not in SUPPORTED_STRUCTURE_SUFFIXES:
            return jsonify(
                {"error": "Supported structure formats are .pdb, .ent, .cif and .mmcif."}
            ), 400

        try:
            contents = uploaded.stream.read(app.config["PDB_MAX_CONTENT_LENGTH"] + 1)
            if len(contents) > app.config["PDB_MAX_CONTENT_LENGTH"]:
                return jsonify(
                    {"error": "The protein structure file exceeds the 10 MB upload limit."}
                ), 413

            analysis_result = analyze_structure(contents, filename)
            return jsonify(
                {
                    "filename": filename[:255],
                    "file_size": len(contents),
                    "analysis": analysis_result,
                    "classification": predict_from_matching_record(analysis_result),
                }
            )
        except PDBAnalysisError as exc:
            return jsonify({"error": str(exc)}), 400
        except ImportError as exc:
            logging.exception("Biopython is unavailable for protein structure analysis")
            return jsonify(
                {
                    "error": (
                        "Protein structure analysis requires Biopython. Install the project requirements "
                        "and restart the application."
                    ),
                    "detail": str(exc),
                }
            ), 503
        except Exception as exc:
            logging.exception("Unexpected error while analyzing protein structure file %s", filename)
            return jsonify(
                {
                    "error": (
                        "Protein structure analysis failed unexpectedly "
                        f"({type(exc).__name__}). The traceback was logged in the Flask terminal."
                    )
                }
            ), 500

    @app.errorhandler(413)
    def request_too_large(_error):
        message = (
            "The PDB upload exceeds the 10 MB limit."
            if request.path.startswith("/api/pdb/")
            else "The upload exceeds the configured size limit."
        )
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), 413
        return render_template("error.html", message=message), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
