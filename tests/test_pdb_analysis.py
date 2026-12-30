from __future__ import annotations

import io
import unittest
from unittest.mock import patch

from app import create_app


def _atom(serial: int, residue: str, chain: str, residue_number: int, x: float) -> str:
    return (
        f"ATOM  {serial:5d} {'CA':>4} {residue:>3} {chain}{residue_number:4d}    "
        f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{20.0:6.2f}          {'C':>2}\n"
    )


PDB_CONTENT = (
    "HEADER    " + "TEST PROTEIN".ljust(40) + "01-JAN-00" + "   " + "1ABC\n"
    + _atom(1, "MET", "A", 1, 1.0)
    + _atom(2, "GLY", "A", 2, 2.0)
    + _atom(3, "ALA", "B", 1, 3.0)
    + _atom(4, "SER", "C", 1, 4.0)
    + "TER\nEND\n"
).encode("ascii")

SINGLE_CHAIN_CONTENT = (
    "HEADER    " + "SINGLE CHAIN PROTEIN".ljust(40) + "01-JAN-00" + "   " + "2ABC\n"
    + _atom(1, "MET", "A", 1, 1.0)
    + _atom(2, "GLY", "A", 2, 2.0)
    + "TER\nEND\n"
).encode("ascii")

CIF_CONTENT = b"""data_TEST
_entry.id TEST
_struct.title 'TEST PROTEIN'
_exptl.method 'X-RAY DIFFRACTION'
_refine.ls_d_res_high 2.0
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . MET A 1 1 ? 1.0 0.0 0.0 1.0 20.0 1 MET A CA 1
ATOM 2 C CA . GLY A 1 2 ? 2.0 0.0 0.0 0.5 22.0 2 GLY A CA 1
#
"""

class ProteinStructureAnalysisRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.testing = True
        self.client = self.app.test_client()

    def upload(self, filename: str, contents: bytes):
        return self.client.post(
            "/api/pdb/analyze",
            data={"file": (io.BytesIO(contents), filename)},
            content_type="multipart/form-data",
        )

    def test_only_classification_and_about_pages_remain_in_navigation(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 302)
        self.assertEqual(home.location, "/analysis")
        self.assertEqual(self.client.get("/pdb-analysis").location, "/analysis")

        classification_response = self.client.get("/analysis")
        self.assertEqual(classification_response.status_code, 200)
        classification = classification_response.get_data(as_text=True)
        self.assertIn("<h1>Protein Function Prediction</h1>", classification)
        self.assertIn("Predict Protein", classification)
        self.assertNotIn("Analyse Protein", classification)
        self.assertNotIn("Analyze Structure", classification)
        self.assertIn('id="prediction-result-card"', classification)
        self.assertIn('id="result-predicted-class"', classification)
        self.assertNotIn("COMPLEX PARTNERS", classification)
        self.assertNotIn("Protein–peptide complex partners", classification)
        self.assertIn("Amino acid counts", classification)
        self.assertIn("Residue mean B-factor", classification)
        self.assertIn("Alpha-carbon positions", classification)
        self.assertIn("Protein Structure Information", classification)
        self.assertIn("3Dmol.js", classification)
        self.assertIn('data-protein-style="cartoon"', classification)
        self.assertIn('data-protein-style="stick"', classification)
        self.assertIn('data-protein-style="sphere"', classification)
        self.assertIn('id="pdb-download-report"', classification)
        self.assertIn("html2pdf.bundle.min.js", classification)
        self.assertIn("3Dmol-min.js", classification)
        self.assertIn('id="pdb-resolution"', classification)
        self.assertNotIn("select-protein-chain", classification)
        self.assertNotIn("select-peptide-chain", classification)
        self.assertNotIn("apply-partner-roles", classification)
        self.assertNotIn("Extracted feature status", classification)
        self.assertIn("Extracted sequences", classification)
        navigation = classification.split('class="side-nav"', 1)[1].split("</nav>", 1)[0]
        self.assertEqual(navigation.count("<a "), 2)
        self.assertIn("Classification", navigation)
        self.assertIn("About Research", navigation)
        self.assertNotIn("Dashboard", classification)
        self.assertNotIn("Explainability", classification)
        self.assertEqual(self.client.get("/about").status_code, 200)

        for route in ("/dashboard", "/results", "/explainability"):
            with self.subTest(route=route):
                self.assertEqual(self.client.get(route).status_code, 404)

    def test_removed_dashboard_and_prediction_apis_are_not_registered(self):
        retired_api_routes = (
            ("GET", "/api/model-info"),
            ("GET", "/api/history"),
            ("GET", "/api/history/1"),
            ("GET", "/api/annotation?protein_id=1ABC&chain_id=A"),
            ("GET", "/api/activity"),
            ("GET", "/api/pdb/latest"),
            ("POST", "/api/upload"),
            ("POST", "/api/predict"),
            ("POST", "/api/explain/global"),
        )
        for method, route in retired_api_routes:
            with self.subTest(route=route):
                response = getattr(self.client, method.lower())(route, json={})
                self.assertEqual(response.status_code, 404)

    def test_pdb_analysis_keeps_sequence_composition_and_structure_features(self):
        response = self.upload("1abc.pdb", PDB_CONTENT)

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        analysis = payload["analysis"]
        self.assertEqual(analysis["pdb_id"], "1ABC")
        self.assertEqual(analysis["protein_chain_count"], 3)
        self.assertEqual(analysis["sequence_length"], 4)
        self.assertEqual(
            [
                (chain["display_id"], chain["sequence"], chain["sequence_length"])
                for chain in analysis["chains"]
            ],
            [("A", "MG", 2), ("B", "A", 1), ("C", "S", 1)],
        )
        self.assertEqual(analysis["chain_ids"], ["A", "B", "C"])
        self.assertEqual(analysis["chain_information_message"], "")
        self.assertEqual(analysis["total_atom_count"], 4)
        self.assertEqual(analysis["alpha_carbon_coordinates"]["total_count"], 4)
        self.assertEqual(analysis["complete_backbone_residue_count"], 0)
        self.assertEqual(analysis["b_factor_statistics"]["count"], 4)
        self.assertEqual(analysis["occupancy_statistics"]["count"], 4)
        for chain in analysis["chains"]:
            self.assertEqual(chain["sequence_length"], len(chain["sequence"]))
            self.assertEqual(
                set(chain["sequence_properties"]),
                {"molecular_weight_da", "isoelectric_point", "gravy", "instability_index", "aromaticity"},
            )
        composition = analysis["chains"][0]["amino_acid_composition"]["counts"]
        self.assertEqual(len(composition), 20)
        self.assertEqual(composition["M"], 1)
        self.assertEqual(composition["G"], 1)
        classification = payload["classification"]
        self.assertEqual(classification["method"], "ProPedia exact-record Random Forest")
        self.assertEqual(classification["status"], "no_match")
        self.assertFalse(classification["prediction_available"])
        self.assertIsNone(classification["predicted_class"])

    def test_cif_resolution_is_reported_as_metadata_only_without_prediction(self):
        response = self.upload("sample.cif", CIF_CONTENT)
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["analysis"]["resolution"], 2.0)
        self.assertFalse(payload["analysis"]["complex_analysis"]["is_complex"])
        self.assertEqual(payload["analysis"]["complex_analysis"]["status"], "single_chain")
        classification = payload["classification"]
        self.assertEqual(classification["status"], "no_chain_pair")
        self.assertFalse(classification["prediction_available"])

    def test_complex_identification_does_not_assume_chain_a_is_protein(self):
        # Chain A is a short 3-residue peptide; Chain B is a longer 8-residue protein.
        complex_pdb = (
            "HEADER    COMPLEX TEST                            01-JAN-00   9XYZ\n"
            "REMARK   2 RESOLUTION.    1.85 ANGSTROMS.\n"
            + "".join(_atom(i + 1, "GLY", "A", i + 1, float(i)) for i in range(3))
            + "".join(_atom(10 + i, "ALA", "B", i + 1, float(i) + 3.5) for i in range(8))
            + "TER\nEND\n"
        ).encode("ascii")
        response = self.upload("complex.pdb", complex_pdb)
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        cx = payload["analysis"]["complex_analysis"]
        self.assertTrue(cx["is_complex"])
        self.assertEqual(cx["status"], "candidate_identified")
        self.assertEqual(cx["protein_chain"]["chain_id"], "B")
        self.assertEqual(cx["protein_chain"]["sequence_length"], 8)
        self.assertEqual(cx["peptide_chain"]["chain_id"], "A")
        self.assertEqual(cx["peptide_chain"]["sequence_length"], 3)
        self.assertAlmostEqual(cx["min_heavy_atom_distance_angstrom"], 1.5, places=3)
        self.assertFalse(cx["roles_confirmed_for_model"])

        classification = payload["classification"]
        self.assertEqual(classification["status"], "no_match")
        self.assertFalse(classification["prediction_available"])
        self.assertIsNone(classification["predicted_class"])

    def test_user_selected_partner_chains_helper_still_validates(self):
        from utils.pdb_analysis import PDBAnalysisError, analyze_structure

        complex_pdb = (
            "HEADER    COMPLEX TEST                            01-JAN-00   9XYZ\n"
            + "".join(_atom(i + 1, "GLY", "A", i + 1, float(i)) for i in range(3))
            + "".join(_atom(10 + i, "ALA", "B", i + 1, float(i) + 3.5) for i in range(8))
            + "TER\nEND\n"
        ).encode("ascii")
        result = analyze_structure(complex_pdb, "complex.pdb", protein_chain_id="A", peptide_chain_id="B")
        self.assertEqual(result["complex_analysis"]["selection_mode"], "user_selected")
        with self.assertRaises(PDBAnalysisError):
            analyze_structure(complex_pdb, "complex.pdb", protein_chain_id="A", peptide_chain_id="A")
        with self.assertRaises(PDBAnalysisError):
            analyze_structure(complex_pdb, "complex.pdb", protein_chain_id="Z")

    def test_single_chain_pdb_has_one_chain_and_requested_notice(self):
        response = self.upload("2abc.pdb", SINGLE_CHAIN_CONTENT)
        self.assertEqual(response.status_code, 200)
        analysis = response.get_json()["analysis"]
        self.assertEqual(analysis["protein_chain_count"], 1)
        self.assertEqual(analysis["chain_ids"], ["A"])
        self.assertEqual(analysis["chains"][0]["sequence"], "MG")
        self.assertEqual(analysis["chains"][0]["sequence_length"], 2)
        self.assertEqual(
            analysis["chain_information_message"],
            "Only one protein chain found. Chain B and Chain C are not present in this PDB file.",
        )

    def test_pdb_and_mmcif_formats_are_parsed(self):
        uploads = (
            ("1abc.ent", PDB_CONTENT),
            ("sample.cif", CIF_CONTENT),
            ("sample.mmcif", CIF_CONTENT),
        )
        for filename, contents in uploads:
            with self.subTest(filename=filename):
                response = self.upload(filename, contents)
                self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                self.assertTrue(response.get_json()["analysis"]["chains"])

    def test_invalid_structure_and_unsupported_format_return_clear_errors(self):
        invalid = self.upload("invalid.pdb", b"not a structure")
        unsupported = self.upload("notes.txt", b"not a structure")
        self.assertEqual(invalid.status_code, 400)
        self.assertIn("error", invalid.get_json())
        self.assertEqual(unsupported.status_code, 400)
        self.assertIn("Supported structure formats", unsupported.get_json()["error"])

    def test_blast_annotation_routes_are_not_used_by_classification_page(self):
        self.assertEqual(self.client.post("/api/pdb/annotate").status_code, 404)
        self.assertEqual(self.client.get("/api/pdb/annotation-status/job").status_code, 404)

    def test_1lyz_upload_reports_no_exact_dataset_record(self):
        one_lyz = PDB_CONTENT.replace(b"1ABC", b"1LYZ")
        response = self.upload("1LYZ.pdb", one_lyz)
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["analysis"]["pdb_id"], "1LYZ")
        self.assertEqual(payload["classification"]["status"], "no_match")
        self.assertFalse(payload["classification"]["prediction_available"])
        self.assertIn("No exact ProPedia record matches PDB 1LYZ", payload["classification"]["message"])

    def test_exact_record_prediction_is_connected_to_upload_response(self):
        prediction = {
            "status": "predicted_from_matching_record",
            "method": "ProPedia exact-record Random Forest",
            "model_loaded": True,
            "prediction_available": True,
            "predicted_class": "HYDROLASE",
            "record_id": "fixture-record",
        }
        with patch("app.predict_from_matching_record", return_value=prediction) as predict:
            response = self.upload("1abc.pdb", PDB_CONTENT)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["classification"]["predicted_class"], "HYDROLASE")
        predict.assert_called_once()


if __name__ == "__main__":
    unittest.main()
