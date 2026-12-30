
from __future__ import annotations

from collections import Counter
from io import StringIO
from pathlib import Path
from statistics import fmean, median


SUPPORTED_STRUCTURE_SUFFIXES = {".pdb", ".ent", ".cif", ".mmcif"}
MAX_REPORTED_RESIDUES = 1_000
MAX_REPORTED_ALPHA_CARBONS = 1_000
BACKBONE_ATOMS = ("N", "CA", "C", "O")
STANDARD_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
COMMON_CHAIN_IDS = ("A", "B", "C")


class PDBAnalysisError(ValueError):
    """The uploaded file is not a supported protein structure."""


def _biopython_pdb_modules():
    try:
        from Bio.PDB.MMCIFParser import MMCIFParser
        from Bio.PDB.PDBParser import PDBParser
        from Bio.PDB.PDBExceptions import PDBConstructionException
        from Bio.PDB.Polypeptide import is_aa
    except ImportError as exc:
        if not any(extension in str(exc) for extension in ("ccealign", "_aligncore")):
            raise

        import sys
        import types
        import Bio

        for module_name in tuple(sys.modules):
            if module_name == "Bio.PDB" or module_name.startswith("Bio.PDB."):
                del sys.modules[module_name]

        package = types.ModuleType("Bio.PDB")
        package.__path__ = [str(Path(Bio.__file__).parent / "PDB")]
        package.__package__ = "Bio.PDB"
        sys.modules["Bio.PDB"] = package
        Bio.PDB = package

        from Bio.PDB.MMCIFParser import MMCIFParser
        from Bio.PDB.PDBExceptions import PDBConstructionException
        from Bio.PDB.PDBParser import PDBParser
        from Bio.PDB.Polypeptide import is_aa

    return PDBParser, MMCIFParser, PDBConstructionException, is_aa


def _summary(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "min": None, "mean": None, "median": None, "max": None}

    return {
        "count": len(values),
        "min": min(values),
        "mean": fmean(values),
        "median": median(values),
        "max": max(values),
    }


def _sequence_metric(sequence: str, method: str) -> float | None:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    analysis = ProteinAnalysis(sequence)

    try:
        return float(getattr(analysis, method)())
    except (KeyError, ValueError):
        return None


def _composition(sequence: str) -> dict:
    observed_counts = Counter(sequence)

    standard_counts = {
        amino_acid: observed_counts[amino_acid]
        for amino_acid in STANDARD_AMINO_ACIDS
    }

    other_counts = {
        amino_acid: count
        for amino_acid, count in sorted(observed_counts.items())
        if amino_acid not in STANDARD_AMINO_ACIDS
    }

    counts = {**standard_counts, **other_counts}

    return {
        "counts": counts,
        "other_counts": other_counts,
        "percentages": {
            amino_acid: round(count / len(sequence) * 100, 4)
            for amino_acid, count in counts.items()
        },
    }


def _chain_information_message(chains: list[dict]) -> str:
    messages = []

    if len(chains) == 1:
        messages.append("Only one protein chain found.")

    available_chain_ids = {chain["display_id"] for chain in chains}

    absent_chain_ids = (
        [
            chain_id
            for chain_id in COMMON_CHAIN_IDS
            if chain_id not in available_chain_ids
        ]
        if available_chain_ids.intersection(COMMON_CHAIN_IDS)
        else []
    )

    if absent_chain_ids:
        chain_names = [f"Chain {chain_id}" for chain_id in absent_chain_ids]

        if len(chain_names) == 1:
            absent_chain_names = chain_names[0]
        elif len(chain_names) == 2:
            absent_chain_names = " and ".join(chain_names)
        else:
            absent_chain_names = (
                f"{', '.join(chain_names[:-1])}, and {chain_names[-1]}"
            )

        verb = "is" if len(chain_names) == 1 else "are"

        messages.append(
            f"{absent_chain_names} {verb} not present in this PDB file."
        )

    return " ".join(messages)


def _min_heavy_atom_distance(coords_a: list[tuple[float, float, float]], coords_b: list[tuple[float, float, float]]) -> float | None:
    """Minimum Euclidean distance (Å) between two chains' observed heavy atoms."""
    if not coords_a or not coords_b:
        return None
    import math

    # Use numpy when available for speed on larger protein chains.
    try:
        import numpy as np

        a = np.asarray(coords_a, dtype=float)
        b = np.asarray(coords_b, dtype=float)
        min_sq = float("inf")
        # Process in chunks to bound peak memory on large structures.
        chunk = 256
        for start in range(0, len(a), chunk):
            diff = a[start:start + chunk, None, :] - b[None, :, :]
            sq = np.sum(diff * diff, axis=2)
            local_min = float(sq.min())
            if local_min < min_sq:
                min_sq = local_min
        return round(math.sqrt(min_sq), 3) if math.isfinite(min_sq) else None
    except Exception:
        min_sq = min(
            (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2
            for ax, ay, az in coords_a
            for bx, by, bz in coords_b
        )
        return round(math.sqrt(min_sq), 3)


def _analyze_complex_partners(
    chains: list[dict],
    chain_heavy_coords: dict[str, list[tuple[float, float, float]]],
    protein_chain_id: str | None = None,
    peptide_chain_id: str | None = None,
) -> dict:
    """Identify candidate or user-selected protein and peptide chains without assuming chain A is protein."""
    by_id = {chain["display_id"]: chain for chain in chains}
    available_ids = [chain["display_id"] for chain in chains]

    def _clean_choice(value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    requested_protein = _clean_choice(protein_chain_id)
    requested_peptide = _clean_choice(peptide_chain_id)

    if requested_protein is not None and requested_protein not in by_id:
        raise PDBAnalysisError(
            f"Selected protein chain '{requested_protein}' was not found in this structure "
            f"(available chains: {', '.join(available_ids)})."
        )
    if requested_peptide is not None and requested_peptide not in by_id:
        raise PDBAnalysisError(
            f"Selected peptide chain '{requested_peptide}' was not found in this structure "
            f"(available chains: {', '.join(available_ids)})."
        )
    if requested_protein is not None and requested_peptide is not None and requested_protein == requested_peptide:
        raise PDBAnalysisError("Protein and peptide partners must be two different chains.")

    if len(chains) < 2:
        return {
            "is_complex": False,
            "status": "single_chain",
            "selection_mode": "not_applicable",
            "roles_confirmed_for_model": False,
            "protein_chain": None,
            "peptide_chain": None,
            "min_heavy_atom_distance_angstrom": None,
            "chains_summary": [
                {
                    "chain_id": chain["display_id"],
                    "sequence_length": chain["sequence_length"],
                    "atom_count": chain["atom_count"],
                }
                for chain in chains
            ],
            "note": (
                "Only one protein chain was found in the first model. "
                "A protein–peptide complex requires at least two distinct chains."
            ),
        }

    # Sort by residue count ascending to inspect candidate peptide (shorter) vs protein (longer).
    # Never assume chain A is the protein.
    ordered = sorted(chains, key=lambda c: (c["sequence_length"], c["display_id"]))
    shortest = ordered[0]
    longest = ordered[-1]
    equal_length_ambiguity = shortest["sequence_length"] == longest["sequence_length"]

    if requested_protein is not None and requested_peptide is not None:
        selection_mode = "user_selected"
        protein_chain = by_id[requested_protein]
        peptide_chain = by_id[requested_peptide]
    elif requested_protein is not None:
        selection_mode = "user_selected_partial"
        protein_chain = by_id[requested_protein]
        others = [c for c in ordered if c["display_id"] != requested_protein]
        peptide_chain = others[0]
    elif requested_peptide is not None:
        selection_mode = "user_selected_partial"
        peptide_chain = by_id[requested_peptide]
        others = [c for c in ordered if c["display_id"] != requested_peptide]
        protein_chain = others[-1]
    else:
        selection_mode = "length_heuristic_candidate"
        peptide_chain = shortest
        protein_chain = longest

    p_id = protein_chain["display_id"]
    pep_id = peptide_chain["display_id"]
    min_distance = _min_heavy_atom_distance(
        chain_heavy_coords.get(p_id, []),
        chain_heavy_coords.get(pep_id, []),
    )

    if selection_mode == "user_selected":
        status = "user_selected"
        note = (
            f"Partner roles were selected by the user (Protein: Chain {p_id}, {protein_chain['sequence_length']} aa; "
            f"Peptide: Chain {pep_id}, {peptide_chain['sequence_length']} aa). "
            "Exact training partner-assignment conventions still require verification against the original notebook."
        )
    elif equal_length_ambiguity:
        status = "ambiguous_equal_length"
        note = (
            f"Multiple chains share the same length ({longest['sequence_length']} aa). "
            "Chain A is not assumed to be the protein; please select the protein and peptide chains explicitly."
        )
    elif len(chains) > 2:
        status = "multi_chain_candidate"
        note = (
            f"{len(chains)} chains detected. Candidate partners are assigned by sequence length "
            f"(Protein candidate: Chain {p_id}, {protein_chain['sequence_length']} aa; "
            f"Peptide candidate: Chain {pep_id}, {peptide_chain['sequence_length']} aa) rather than assuming chain A is the protein. "
            "Confirm the exact interacting pair if the complex includes multiple receptor chains."
        )
    else:
        status = "candidate_identified"
        note = (
            f"Candidate partners identified by sequence length (not by chain label): "
            f"Protein candidate Chain {p_id} ({protein_chain['sequence_length']} aa), "
            f"Peptide candidate Chain {pep_id} ({peptide_chain['sequence_length']} aa). "
            "Roles remain unverified for model prediction without the original training notebook."
        )

    def _partner_payload(chain: dict) -> dict:
        props = chain["sequence_properties"]
        return {
            "chain_id": chain["display_id"],
            "sequence_length": chain["sequence_length"],
            "atom_count": chain["atom_count"],
            "molecular_weight_da": props["molecular_weight_da"],
            "isoelectric_point": props["isoelectric_point"],
            "gravy": props["gravy"],
            "instability_index": props["instability_index"],
            "aromaticity": props["aromaticity"],
        }

    return {
        "is_complex": True,
        "status": status,
        "selection_mode": selection_mode,
        "roles_confirmed_for_model": False,
        "protein_chain": _partner_payload(protein_chain),
        "peptide_chain": _partner_payload(peptide_chain),
        "min_heavy_atom_distance_angstrom": min_distance,
        "proximity_note": (
            "Minimum observed heavy-atom distance between the selected/candidate chains is shown for "
            "basic complex inspection only; it is NOT substituted for the model's trained contact features."
        ),
        "chains_summary": [
            {
                "chain_id": chain["display_id"],
                "sequence_length": chain["sequence_length"],
                "atom_count": chain["atom_count"],
            }
            for chain in chains
        ],
        "note": note,
    }


def analyze_structure(
    contents: bytes,
    filename: str,
    protein_chain_id: str | None = None,
    peptide_chain_id: str | None = None,
) -> dict:
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_STRUCTURE_SUFFIXES:
        raise PDBAnalysisError(
            "Supported structure formats are .pdb, .ent, .cif and .mmcif."
        )

    if not contents:
        raise PDBAnalysisError("The uploaded protein structure file is empty.")

    if b"\x00" in contents:
        raise PDBAnalysisError(
            "The file contains binary data, not a text protein structure."
        )

    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PDBAnalysisError(
            "The structure file must contain readable UTF-8 or ASCII text."
        ) from exc

    PDBParser, MMCIFParser, PDBConstructionException, is_aa = (
        _biopython_pdb_modules()
    )

    parser = (
        MMCIFParser(QUIET=True)
        if suffix in {".cif", ".mmcif"}
        else PDBParser(PERMISSIVE=False, QUIET=True)
    )

    try:
        structure = parser.get_structure(
            "uploaded_protein", StringIO(text)
        )
    except (
        PDBConstructionException,
        ValueError,
        IndexError,
        KeyError,
        TypeError,
    ) as exc:
        format_name = (
            "mmCIF" if suffix in {".cif", ".mmcif"} else "PDB"
        )

        raise PDBAnalysisError(
            f"Biopython could not parse this file as a valid {format_name} structure."
        ) from exc

    models = list(structure.get_models())

    if not models:
        raise PDBAnalysisError(
            "The structure file does not contain a coordinate model."
        )

    from Bio.Data.PDBData import protein_letters_3to1_extended

    first_model = models[0]

    chains = []
    chain_heavy_coords: dict[str, list[tuple[float, float, float]]] = {}
    residues = []
    alpha_carbons = []

    all_protein_b_factors = []
    all_protein_occupancies = []

    total_protein_residue_count = 0
    protein_atom_count = 0

    backbone_counts = Counter()
    complete_backbone_residue_count = 0

    for chain in first_model.get_chains():

        amino_acids = [
            residue
            for residue in chain.get_residues()
            if is_aa(residue, standard=False)
        ]

        if not amino_acids:
            continue

        sequence_letters = []
        chain_b_factors = []
        chain_occupancies = []

        chain_backbone_counts = Counter()
        chain_complete_backbone_count = 0
        chain_atom_count = 0
        heavy_coords: list[tuple[float, float, float]] = []

        for residue in amino_acids:

            residue_name = residue.resname.strip().upper()

            amino_acid = protein_letters_3to1_extended.get(
                residue_name, "X"
            )

            sequence_letters.append(amino_acid)

            atoms = list(residue.get_atoms())

            atom_names = {
                atom.get_name().strip().upper()
                for atom in atoms
            }

            chain_atom_count += len(atoms)
            total_protein_residue_count += 1
            protein_atom_count += len(atoms)

            for atom in atoms:
                element = (getattr(atom, "element", "") or "").strip().upper()
                if element != "H" and element != "D":
                    coord = atom.coord
                    heavy_coords.append((float(coord[0]), float(coord[1]), float(coord[2])))

            for atom_name in BACKBONE_ATOMS:
                if atom_name in atom_names:
                    chain_backbone_counts[atom_name] += 1
                    backbone_counts[atom_name] += 1

            if all(
                atom_name in atom_names
                for atom_name in BACKBONE_ATOMS
            ):
                chain_complete_backbone_count += 1
                complete_backbone_residue_count += 1

            residue_b_factors = [
                float(atom.get_bfactor())
                for atom in atoms
                if atom.get_bfactor() is not None
            ]

            residue_occupancies = [
                float(atom.get_occupancy())
                for atom in atoms
                if atom.get_occupancy() is not None
            ]

            chain_b_factors.extend(residue_b_factors)
            chain_occupancies.extend(residue_occupancies)

            all_protein_b_factors.extend(residue_b_factors)
            all_protein_occupancies.extend(residue_occupancies)

            residue_id = residue.id
            residue_number = int(residue_id[1])
            insertion_code = str(residue_id[2]).strip()

            ca_atom = residue["CA"] if "CA" in residue else None

            ca_coordinate = None

            if ca_atom is not None:

                coordinate = [
                    float(value)
                    for value in ca_atom.coord
                ]

                ca_coordinate = coordinate

                if len(alpha_carbons) < MAX_REPORTED_ALPHA_CARBONS:
                    alpha_carbons.append(
                        {
                            "chain_id": str(chain.id),
                            "display_chain_id": str(chain.id).strip() or "(blank)",
                            "residue_number": residue_number,
                            "insertion_code": insertion_code or None,
                            "amino_acid": amino_acid,
                            "x": coordinate[0],
                            "y": coordinate[1],
                            "z": coordinate[2],
                        }
                    )

            if len(residues) < MAX_REPORTED_RESIDUES:

                residues.append(
                    {
                        "chain_id": str(chain.id),
                        "display_chain_id": str(chain.id).strip() or "(blank)",
                        "residue_number": residue_number,
                        "insertion_code": insertion_code or None,
                        "residue_name": residue_name,
                        "amino_acid": amino_acid,
                        "atom_count": len(atoms),
                        "backbone_atoms_present": [
                            atom_name
                            for atom_name in BACKBONE_ATOMS
                            if atom_name in atom_names
                        ],
                        "missing_backbone_atoms": [
                            atom_name
                            for atom_name in BACKBONE_ATOMS
                            if atom_name not in atom_names
                        ],
                        "mean_b_factor": (
                            fmean(residue_b_factors)
                            if residue_b_factors else None
                        ),
                        "mean_occupancy": (
                            fmean(residue_occupancies)
                            if residue_occupancies else None
                        ),
                        "alpha_carbon": ca_coordinate,
                    }
                )

        sequence = "".join(sequence_letters)

        molecular_weight = _sequence_metric(
            sequence, "molecular_weight"
        )

        display_chain_id = str(chain.id).strip() or "(blank)"
        chain_heavy_coords[display_chain_id] = heavy_coords
        chains.append(
            {
                "chain_id": str(chain.id),
                "display_id": display_chain_id,
                "residue_count": len(amino_acids),
                "sequence_length": len(sequence),
                "sequence": sequence,
                "amino_acid_composition": _composition(sequence),
                "molecular_weight_da": molecular_weight,
                "sequence_properties": {
                    "molecular_weight_da": molecular_weight,
                    "isoelectric_point": _sequence_metric(
                        sequence, "isoelectric_point"
                    ),
                    "gravy": _sequence_metric(sequence, "gravy"),
                    "instability_index": _sequence_metric(
                        sequence, "instability_index"
                    ),
                    "aromaticity": _sequence_metric(
                        sequence, "aromaticity"
                    ),
                },
                "atom_count": chain_atom_count,
                "backbone_atom_counts": {
                    atom_name: chain_backbone_counts[atom_name]
                    for atom_name in BACKBONE_ATOMS
                },
                "complete_backbone_residue_count": (
                    chain_complete_backbone_count
                ),
                "backbone_completeness_percent": round(
                    chain_complete_backbone_count
                    / len(amino_acids) * 100,
                    2,
                ),
                "b_factor_statistics": _summary(chain_b_factors),
                "occupancy_statistics": _summary(chain_occupancies),
            }
        )

    if not chains:
        raise PDBAnalysisError(
            "No protein chains with recognized amino-acid residues were found in the first model."
        )

    # Read PDB header information
    header = getattr(parser, "header", None)

    if suffix in {".pdb", ".ent"}:
        header = parser.get_header()

        # NEW: Extract resolution directly from PDB REMARK 2 if available.
        resolution = header.get("resolution")

        if resolution is None:
            for line in text.splitlines():
                if line.startswith("REMARK   2") and "RESOLUTION." in line:
                    try:
                        resolution = float(
                            line.split("RESOLUTION.", 1)[1].split()[0]
                        )
                    except (ValueError, IndexError):
                        pass
                    break

        header["resolution"] = resolution

    else:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        cif_data = MMCIF2Dict(StringIO(text))

        header = dict(header or {})

        cif_header_keys = {
            "idcode": (
                "_entry.id",
                "_entry_id",
                "_exptl.entry_id",
                "_struct.entry_id",
            ),
            "name": ("_struct.title",),
            "head": (
                "_struct_keywords.pdbx_keywords",
                "_struct_keywords.text",
            ),
            "deposition_date": (
                "_pdbx_database_status.recvd_initial_deposition_date",
            ),
            "structure_method": ("_exptl.method",),
            "resolution": (
                "_refine.ls_d_res_high",
                "_refine_hist.d_res_high",
                "_em_3d_reconstruction.resolution",
            ),
        }

        for header_name, keys in cif_header_keys.items():

            for key in keys:

                values = cif_data.get(key)

                if values and values[0] not in {"?", "."}:

                    value = values[0]

                    if header_name == "resolution":
                        try:
                            value = float(value)
                        except ValueError:
                            continue

                    header[header_name] = value
                    break

    header = header or {}

    b_factor_stats = _summary(all_protein_b_factors)
    occupancy_stats = _summary(all_protein_occupancies)

    total_atom_count = sum(
        1 for _ in structure.get_atoms()
    )

    first_model_atom_count = sum(
        1 for _ in first_model.get_atoms()
    )

    available_alpha_carbon_count = sum(
        1
        for chain in first_model.get_chains()
        for residue in chain.get_residues()
        if is_aa(residue, standard=False) and "CA" in residue
    )

    chain_molecular_weights = [
        chain["molecular_weight_da"]
        for chain in chains
    ]

    total_molecular_weight = (
        sum(chain_molecular_weights)
        if chain_molecular_weights
        and all(value is not None for value in chain_molecular_weights)
        else None
    )

    def optional_header(key: str):
        value = header.get(key)

        if value is None:
            return None

        value = str(value).strip()

        return value or None

    structure_method = optional_header("structure_method")
    complex_analysis = _analyze_complex_partners(
        chains,
        chain_heavy_coords,
        protein_chain_id=protein_chain_id,
        peptide_chain_id=peptide_chain_id,
    )

    return {
        "pdb_id": optional_header("idcode"),
        "title": optional_header("name"),
        "classification": optional_header("head"),
        "deposition_date": optional_header("deposition_date"),
        "structure_method": (
            structure_method
            if structure_method
            and structure_method.lower() != "unknown"
            else None
        ),
        "resolution": header.get("resolution"),
        "model_count": len(models),
        "analyzed_model": 1,
        "protein_chain_count": len(chains),
        "chain_ids": [
            chain["display_id"]
            for chain in chains
        ],
        "chain_information_message": _chain_information_message(chains),
        "chains": chains,
        "sequence_length": total_protein_residue_count,
        "total_residue_count": total_protein_residue_count,
        "total_molecular_weight_da": total_molecular_weight,
        "total_atom_count": total_atom_count,
        "total_atom_count_scope": "All coordinate models",
        "first_model_atom_count": first_model_atom_count,
        "protein_atom_count": protein_atom_count,
        "protein_atom_count_scope": (
            "Protein residues in the first coordinate model"
        ),
        "backbone_atom_counts": {
            atom_name: backbone_counts[atom_name]
            for atom_name in BACKBONE_ATOMS
        },
        "complete_backbone_residue_count": (
            complete_backbone_residue_count
        ),
        "backbone_completeness_percent": round(
            complete_backbone_residue_count
            / total_protein_residue_count * 100,
            2,
        ),
        "b_factor_statistics": b_factor_stats,
        "occupancy_statistics": occupancy_stats,
        "partial_occupancy_atom_count": sum(
            value < 0.999
            for value in all_protein_occupancies
        ),
        "alpha_carbon_coordinates": {
            "items": alpha_carbons,
            "total_count": available_alpha_carbon_count,
            "truncated": (
                available_alpha_carbon_count > len(alpha_carbons)
            ),
        },
        "residues": {
            "items": residues,
            "total_count": total_protein_residue_count,
            "truncated": total_protein_residue_count > len(residues),
        },
        "complex_analysis": complex_analysis,
        "secondary_structure": {
            "computed": False,
            "method": None,
            "note": (
                "Secondary structure was not computed. No DSSP/mkdssp-based "
                "assignment is configured in this application."
            ),
        },
        "interactions": {
            "computed": False,
            "method": None,
            "note": (
                "No structural interactions are reported because this application "
                "does not run a validated interaction-analysis method."
            ),
        },
    }
