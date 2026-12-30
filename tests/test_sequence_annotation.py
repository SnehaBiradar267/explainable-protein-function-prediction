from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from utils.sequence_annotation import (
    BlastMatch,
    BlastAnnotationManager,
    annotate_sequence,
    parse_blast_xml,
)


BLAST_XML = b"""<?xml version="1.0"?>
<BlastOutput>
  <BlastOutput_iterations>
    <Iteration>
      <Iteration_query-len>30</Iteration_query-len>
      <Iteration_hits>
        <Hit>
          <Hit_id>sp|P12345|EXAMPLE</Hit_id>
          <Hit_def>Example enzyme OS=Test organism</Hit_def>
          <Hit_accession>P12345</Hit_accession>
          <Hit_hsps>
            <Hsp>
              <Hsp_bit-score>85.0</Hsp_bit-score>
              <Hsp_evalue>1e-25</Hsp_evalue>
              <Hsp_query-from>1</Hsp_query-from>
              <Hsp_query-to>28</Hsp_query-to>
              <Hsp_hit-from>1</Hsp_hit-from>
              <Hsp_hit-to>28</Hsp_hit-to>
              <Hsp_positive>27</Hsp_positive>
              <Hsp_identity>25</Hsp_identity>
              <Hsp_align-len>28</Hsp_align-len>
            </Hsp>
          </Hit_hsps>
        </Hit>
      </Iteration_hits>
    </Iteration>
  </BlastOutput_iterations>
</BlastOutput>
"""


class SequenceAnnotationTests(unittest.TestCase):
    def test_blast_xml_parser_extracts_alignment_evidence(self):
        matches = parse_blast_xml(BLAST_XML, query_length=30)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].accession, "P12345")
        self.assertEqual(matches[0].title, "Example enzyme OS=Test organism")
        self.assertAlmostEqual(matches[0].identity_percent, 25 / 28 * 100)
        self.assertAlmostEqual(matches[0].similarity_percent, 27 / 28 * 100)
        self.assertAlmostEqual(matches[0].query_coverage_percent, 28 / 30 * 100)
        self.assertEqual(matches[0].evalue, 1e-25)

    def test_reliable_hit_transfers_actual_uniprot_function_annotation(self):
        hit = BlastMatch(
            accession="P12345",
            title="Example enzyme OS=Test organism",
            identity_percent=88.0,
            similarity_percent=94.0,
            query_coverage_percent=96.0,
            evalue=1e-40,
            bit_score=150.0,
        )
        with (
            patch("utils.sequence_annotation.run_blast_search", return_value=[hit]),
            patch(
                "utils.sequence_annotation.fetch_uniprot_annotation",
                return_value={
                    "accession": "P12345",
                    "protein_name": "Example enzyme",
                    "function": "Catalyzes the documented reaction.",
                    "ec_numbers": ["3.1.1.1"],
                    "keywords": ["Hydrolase"],
                },
            ) as fetch_annotation,
        ):
            result = annotate_sequence("A" * 30)

        self.assertEqual(result["status"], "annotated")
        self.assertEqual(result["functional_class"], "Hydrolase")
        self.assertEqual(
            result["class_definition"],
            "EC class 3 enzymes catalyze hydrolysis reactions.",
        )
        self.assertEqual(result["functional_annotation"], "Catalyzes the documented reaction.")
        self.assertEqual(result["match"]["accession"], "P12345")
        self.assertEqual(result["match"]["identity_percent"], 88.0)
        self.assertEqual(result["match"]["similarity_percent"], 94.0)
        self.assertEqual(result["match"]["query_coverage_percent"], 96.0)
        self.assertEqual(result["database_source"], "UniProtKB/Swiss-Prot")
        self.assertIn("positive-scoring similarity", result["evidence"])
        fetch_annotation.assert_called_once_with("P12345")

    def test_weak_match_does_not_transfer_an_annotation(self):
        hit = BlastMatch(
            accession="P12345",
            title="Possible homolog",
            identity_percent=24.0,
            similarity_percent=30.0,
            query_coverage_percent=50.0,
            evalue=0.01,
            bit_score=12.0,
        )
        with (
            patch("utils.sequence_annotation.run_blast_search", return_value=[hit]),
            patch("utils.sequence_annotation.fetch_uniprot_annotation") as fetch_annotation,
        ):
            result = annotate_sequence("A" * 30)

        self.assertEqual(result["status"], "no_reliable_match")
        self.assertEqual(result["functional_class"], "Unclassified")
        self.assertIsNone(result["match"])
        self.assertEqual(result["best_candidate"]["accession"], "P12345")
        self.assertIn("reliability thresholds", result["message"])
        fetch_annotation.assert_not_called()

    def test_missing_function_annotation_is_not_reported_as_a_class(self):
        hit = BlastMatch(
            accession="P12345",
            title="Example protein",
            identity_percent=80.0,
            similarity_percent=85.0,
            query_coverage_percent=90.0,
            evalue=1e-30,
            bit_score=120.0,
        )
        with (
            patch("utils.sequence_annotation.run_blast_search", return_value=[hit]),
            patch(
                "utils.sequence_annotation.fetch_uniprot_annotation",
                return_value={
                    "accession": "P12345",
                    "protein_name": "Example protein",
                    "function": None,
                    "ec_numbers": [],
                    "keywords": [],
                },
            ),
        ):
            result = annotate_sequence("A" * 30)

        self.assertEqual(result["status"], "no_function_annotation")
        self.assertEqual(result["functional_class"], "Unclassified")
        self.assertIn("curated FUNCTION annotation", result["message"])

    def test_function_class_uses_curated_swissprot_keyword_when_ec_is_absent(self):
        hit = BlastMatch(
            accession="P12345",
            title="Example modifier protein",
            identity_percent=80.0,
            similarity_percent=90.0,
            query_coverage_percent=90.0,
            evalue=1e-30,
            bit_score=120.0,
        )
        with (
            patch("utils.sequence_annotation.run_blast_search", return_value=[hit]),
            patch(
                "utils.sequence_annotation.fetch_uniprot_annotation",
                return_value={
                    "accession": "P12345",
                    "protein_name": "Example modifier protein",
                    "function": "Conjugates ubiquitin-like modifiers.",
                    "ec_numbers": [],
                    "keywords": ["Ubl conjugation"],
                },
            ),
        ):
            result = annotate_sequence("A" * 30)

        self.assertEqual(result["status"], "annotated")
        self.assertEqual(result["functional_class"], "Protein-modification protein")
        self.assertIn("curated keyword: Ubl conjugation", result["class_basis"])

    def test_uses_next_reliable_match_when_best_has_no_function(self):
        hits = [
            BlastMatch(
                accession="P12345",
                title="Uncharacterized protein",
                identity_percent=90.0,
                similarity_percent=95.0,
                query_coverage_percent=95.0,
                evalue=1e-50,
                bit_score=180.0,
            ),
            BlastMatch(
                accession="Q54321",
                title="Annotated enzyme",
                identity_percent=75.0,
                similarity_percent=80.0,
                query_coverage_percent=90.0,
                evalue=1e-30,
                bit_score=120.0,
            ),
        ]
        with (
            patch("utils.sequence_annotation.run_blast_search", return_value=hits),
            patch(
                "utils.sequence_annotation.fetch_uniprot_annotation",
                side_effect=[
                    {
                        "accession": "P12345",
                        "protein_name": "Uncharacterized protein",
                        "function": None,
                        "ec_numbers": [],
                        "keywords": [],
                    },
                    {
                        "accession": "Q54321",
                        "protein_name": "Annotated enzyme",
                        "function": "Catalyzes the documented reaction.",
                        "ec_numbers": ["2.7.1.1"],
                        "keywords": ["Transferase"],
                    },
                ],
            ) as fetch_annotation,
        ):
            result = annotate_sequence("A" * 30)

        self.assertEqual(result["status"], "annotated")
        self.assertEqual(result["match"]["accession"], "Q54321")
        self.assertEqual(result["match"]["protein_name"], "Annotated enzyme")
        self.assertEqual(result["functional_class"], "Transferase")
        self.assertEqual(fetch_annotation.call_count, 2)

    def test_short_sequence_does_not_call_external_search(self):
        with patch("utils.sequence_annotation.run_blast_search") as run_search:
            result = annotate_sequence("ACDEFG")

        self.assertEqual(result["status"], "no_reliable_match")
        self.assertEqual(result["query_length"], 6)
        self.assertIsNone(result["match"])
        run_search.assert_not_called()

    def test_background_annotation_cache_reuses_same_sequence(self):
        calls = []

        def annotation(sequence):
            calls.append(sequence)
            return {
                "status": "annotated",
                "functional_class": "Hydrolase",
                "match": {
                    "protein_name": "Cached enzyme",
                    "accession": "P00001",
                    "identity_percent": 100.0,
                    "similarity_percent": 100.0,
                    "query_coverage_percent": 100.0,
                },
            }

        with TemporaryDirectory(ignore_cleanup_errors=True) as temporary_directory:
            manager = BlastAnnotationManager(
                Path(temporary_directory) / "cache.sqlite3",
                annotation_function=annotation,
            )
            first = manager.submit("PDB1", "A", "ACDEFG" * 5)
            for _ in range(50):
                first_job = manager.get(first)
                if first_job["status"] == "completed":
                    break
                time.sleep(0.01)
            second = manager.submit("PDB1", "B", "ACDEFG" * 5)
            second_job = manager.get(second)

        self.assertEqual(calls, ["ACDEFG" * 5])
        self.assertEqual(manager.get(first)["status"], "completed")
        self.assertEqual(manager.get(second)["status"], "completed")


if __name__ == "__main__":
    unittest.main()
