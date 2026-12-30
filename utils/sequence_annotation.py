from __future__ import annotations

import json
import hashlib
import math
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, Thread
from typing import Callable


BLAST_URL = "https://blast.ncbi.nlm.nih.gov/Blast.cgi"
UNIPROT_URL = "https://rest.uniprot.org/uniprotkb"
BLAST_DATABASE = "swissprot"
BLAST_PROGRAM = "blastp"
BLAST_EXPECT = 1e-5
BLAST_HIT_LIMIT = 10
MIN_SEQUENCE_LENGTH = 20
MAX_SEQUENCE_LENGTH = 10_000
MIN_IDENTITY_PERCENT = 30.0
MIN_QUERY_COVERAGE_PERCENT = 70.0
MAX_EVALUE = 1e-5
MAX_ANNOTATION_LOOKUPS = 5
REQUEST_TIMEOUT_SECONDS = 20
MAX_SEARCH_WAIT_SECONDS = 300
POLL_INTERVAL_SECONDS = 10
USER_AGENT = "ProteinStructureResearchConsole/1.0"

EC_CLASS_DETAILS = {
    "1": ("Oxidoreductase", "EC class 1 enzymes catalyze oxidation-reduction reactions."),
    "2": ("Transferase", "EC class 2 enzymes transfer functional groups."),
    "3": ("Hydrolase", "EC class 3 enzymes catalyze hydrolysis reactions."),
    "4": ("Lyase", "EC class 4 enzymes add or remove groups without hydrolysis."),
    "5": ("Isomerase", "EC class 5 enzymes catalyze intramolecular rearrangements."),
    "6": ("Ligase", "EC class 6 enzymes join molecules using energy input."),
    "7": ("Translocase", "EC class 7 enzymes catalyze transmembrane movement."),
}
KEYWORD_CLASS_DETAILS = {
    "oxidoreductase": EC_CLASS_DETAILS["1"],
    "transferase": EC_CLASS_DETAILS["2"],
    "hydrolase": EC_CLASS_DETAILS["3"],
    "lyase": EC_CLASS_DETAILS["4"],
    "isomerase": EC_CLASS_DETAILS["5"],
    "ligase": EC_CLASS_DETAILS["6"],
    "translocase": EC_CLASS_DETAILS["7"],
    "dna-binding": ("Nucleic-acid-binding protein", "UniProtKB/Swiss-Prot annotates DNA binding as a curated keyword."),
    "rna-binding": ("Nucleic-acid-binding protein", "UniProtKB/Swiss-Prot annotates RNA binding as a curated keyword."),
    "nucleic acid-binding": ("Nucleic-acid-binding protein", "UniProtKB/Swiss-Prot annotates nucleic-acid binding as a curated keyword."),
    "transport": ("Transport protein", "UniProtKB/Swiss-Prot annotates transport as a curated keyword."),
    "ion transport": ("Transport protein", "UniProtKB/Swiss-Prot annotates ion transport as a curated keyword."),
    "protein transport": ("Transport protein", "UniProtKB/Swiss-Prot annotates protein transport as a curated keyword."),
    "signal transduction": ("Signaling protein", "UniProtKB/Swiss-Prot annotates signal transduction as a curated keyword."),
    "receptor": ("Signaling protein", "UniProtKB/Swiss-Prot annotates receptor activity as a curated keyword."),
    "structural protein": ("Structural protein", "UniProtKB/Swiss-Prot annotates structural protein as a curated keyword."),
    "immune response": ("Immune/defense protein", "UniProtKB/Swiss-Prot annotates immune response as a curated keyword."),
    "defense response": ("Immune/defense protein", "UniProtKB/Swiss-Prot annotates defense response as a curated keyword."),
    "ubiquitin": ("Protein-modification protein", "UniProtKB/Swiss-Prot annotates ubiquitin as a curated keyword."),
    "ubiquitination": ("Protein-modification protein", "UniProtKB/Swiss-Prot annotates ubiquitination as a curated keyword."),
    "ubl conjugation": ("Protein-modification protein", "UniProtKB/Swiss-Prot annotates Ubl conjugation as a curated keyword."),
}


class SequenceAnnotationError(RuntimeError):
    """A remote sequence search or annotation service could not be used."""


@dataclass(frozen=True)
class BlastMatch:
    accession: str
    title: str
    identity_percent: float
    similarity_percent: float
    query_coverage_percent: float
    evalue: float
    bit_score: float


def _request_bytes(
    url: str,
    params: dict[str, str],
    *,
    method: str = "GET",
) -> bytes:
    encoded = urllib.parse.urlencode(params).encode("utf-8")
    if method == "POST":
        request = urllib.request.Request(
            url,
            data=encoded,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
    else:
        separator = "&" if "?" in url else "?"
        request = urllib.request.Request(
            f"{url}{separator}{encoded.decode('utf-8')}",
            headers={"User-Agent": USER_AGENT},
        )

    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise SequenceAnnotationError(
            f"The sequence service returned HTTP {exc.code}."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None)
        detail = str(reason or exc)
        raise SequenceAnnotationError(
            f"The sequence service could not be reached: {detail}"
        ) from exc


def parse_blast_xml(xml_data: bytes, query_length: int) -> list[BlastMatch]:
    try:
        root = ET.fromstring(xml_data)
    except ET.ParseError as exc:
        raise SequenceAnnotationError("NCBI BLAST returned invalid XML.") from exc
    if root.tag != "BlastOutput":
        raise SequenceAnnotationError("NCBI BLAST returned an unexpected XML format.")

    matches = []
    for hit in root.findall(".//Hit"):
        hsps = hit.findall("./Hit_hsps/Hsp")
        if not hsps:
            continue
        ranked_hsps = []
        for candidate in hsps:
            try:
                score = float(candidate.findtext("Hsp_bit-score", "0"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(score):
                ranked_hsps.append((score, candidate))
        if not ranked_hsps:
            continue
        _, hsp = max(ranked_hsps, key=lambda item: item[0])
        try:
            alignment_length = int(hsp.findtext("Hsp_align-len", "0"))
            identity_count = int(hsp.findtext("Hsp_identity", "0"))
            positive_text = hsp.findtext("Hsp_positive")
            positive_count = (
                int(positive_text)
                if positive_text is not None
                else identity_count
            )
            query_from = int(hsp.findtext("Hsp_query-from", "0"))
            query_to = int(hsp.findtext("Hsp_query-to", "0"))
            evalue = float(hsp.findtext("Hsp_evalue", "inf"))
            bit_score = float(hsp.findtext("Hsp_bit-score", "0"))
        except (OverflowError, TypeError, ValueError):
            continue

        if (
            alignment_length <= 0
            or identity_count < 0
            or positive_count < identity_count
            or positive_count > alignment_length
            or query_length <= 0
            or query_from <= 0
            or query_to <= 0
            or not math.isfinite(evalue)
            or not math.isfinite(bit_score)
        ):
            continue

        identity_percent = 100.0 * identity_count / alignment_length
        similarity_percent = 100.0 * positive_count / alignment_length
        aligned_query_residues = min(query_length, abs(query_to - query_from) + 1)
        query_coverage_percent = 100.0 * aligned_query_residues / query_length
        accession = (hit.findtext("Hit_accession") or "").strip()
        title = (hit.findtext("Hit_def") or "").strip()
        if not accession:
            continue

        matches.append(
            BlastMatch(
                accession=accession,
                title=title,
                identity_percent=identity_percent,
                similarity_percent=similarity_percent,
                query_coverage_percent=query_coverage_percent,
                evalue=evalue,
                bit_score=bit_score,
            )
        )

    return sorted(matches, key=lambda match: (-match.bit_score, match.evalue))


def run_blast_search(sequence: str) -> list[BlastMatch]:
    submitted = _request_bytes(
        BLAST_URL,
        {
            "CMD": "Put",
            "PROGRAM": BLAST_PROGRAM,
            "DATABASE": BLAST_DATABASE,
            "QUERY": sequence,
            "EXPECT": str(BLAST_EXPECT),
            "HITLIST_SIZE": str(BLAST_HIT_LIMIT),
            "FORMAT_TYPE": "XML",
            "TOOL": USER_AGENT,
        },
        method="POST",
    ).decode("utf-8", errors="replace")
    rid_match = re.search(r"\bRID\s*=\s*([A-Z0-9-]+)", submitted, re.IGNORECASE)
    if rid_match is None:
        raise SequenceAnnotationError(
            "NCBI BLAST did not return a search identifier. Try again later."
        )

    rid = rid_match.group(1)
    rtoe_match = re.search(r"\bRTOE\s*=\s*(\d+)", submitted, re.IGNORECASE)
    initial_wait = int(rtoe_match.group(1)) if rtoe_match else 0
    if initial_wait > MAX_SEARCH_WAIT_SECONDS:
        raise SequenceAnnotationError(
            "NCBI BLAST estimated a search time longer than this request allows."
        )
    if initial_wait:
        time.sleep(initial_wait)

    deadline = time.monotonic() + MAX_SEARCH_WAIT_SECONDS
    while True:
        status_text = _request_bytes(
            BLAST_URL,
            {"CMD": "Get", "RID": rid, "FORMAT_OBJECT": "SearchInfo"},
        ).decode("utf-8", errors="replace")
        status_match = re.search(
            r"(?:\bStatus\s*=\s*|<Status>\s*)([A-Z]+)",
            status_text,
            re.IGNORECASE,
        )
        if status_match is None:
            raise SequenceAnnotationError(
                "NCBI BLAST returned an unrecognized search status."
            )

        status = status_match.group(1).upper()
        if status == "READY":
            if re.search(r"ThereAreHits\s*=\s*no", status_text, re.IGNORECASE):
                return []
            xml_data = _request_bytes(
                BLAST_URL,
                {"CMD": "Get", "RID": rid, "FORMAT_TYPE": "XML"},
            )
            return parse_blast_xml(xml_data, len(sequence))
        if status in {"FAILED", "UNKNOWN"}:
            raise SequenceAnnotationError(
                f"NCBI BLAST reported that the search status is {status.lower()}."
            )
        if status != "WAITING":
            raise SequenceAnnotationError(
                "NCBI BLAST returned an unrecognized search status."
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SequenceAnnotationError(
                f"NCBI BLAST did not finish before the {MAX_SEARCH_WAIT_SECONDS}-second request limit."
            )
        time.sleep(min(POLL_INTERVAL_SECONDS, remaining))


def _normalize_accession(accession: str) -> str:
    parts = accession.split("|")
    if len(parts) >= 3 and parts[0].lower() in {"sp", "tr"}:
        return parts[1]
    return accession.strip()


def _hit_name(title: str) -> str:
    name = title.split(" OS=", 1)[0].strip()
    parts = name.split("|")
    if len(parts) >= 3 and parts[0].lower() in {"sp", "tr"}:
        name = parts[2].strip()
    return name or "Protein name unavailable"


def fetch_uniprot_annotation(accession: str) -> dict | None:
    normalized_accession = _normalize_accession(accession)
    url = f"{UNIPROT_URL}/{urllib.parse.quote(normalized_accession, safe='')}.json"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise SequenceAnnotationError(
            f"UniProt annotation lookup returned HTTP {exc.code}."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None)
        detail = str(reason or exc)
        raise SequenceAnnotationError(
            f"UniProt annotation lookup could not be reached: {detail}"
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SequenceAnnotationError(
            "UniProt returned an unreadable annotation response."
        ) from exc

    description = data.get("proteinDescription") or {}
    recommended = description.get("recommendedName") or {}
    full_name = recommended.get("fullName") or {}
    protein_name = full_name.get("value")
    if not protein_name:
        alternatives = description.get("alternativeNames") or []
        if alternatives:
            protein_name = (alternatives[0].get("fullName") or {}).get("value")

    organism = None
    organism_data = data.get("organism") or {}
    organism = organism_data.get("scientificName") or organism_data.get("commonName")

    function_texts = []
    for comment in data.get("comments") or []:
        if comment.get("commentType") != "FUNCTION":
            continue
        function_texts.extend(
            text.get("value", "").strip()
            for text in comment.get("texts") or []
            if text.get("value", "").strip()
        )

    ec_numbers = [
        item.get("value", "").strip()
        for item in recommended.get("ecNumbers") or []
        if item.get("value", "").strip()
    ]
    keywords = [
        item.get("name", "").strip()
        for item in data.get("keywords") or []
        if item.get("name", "").strip()
    ]

    return {
        "accession": data.get("primaryAccession") or normalized_accession,
        "protein_name": protein_name,
        "organism": organism,
        "function": " ".join(function_texts) or None,
        "ec_numbers": ec_numbers,
        "keywords": keywords,
    }


def _match_payload(
    match: BlastMatch,
    protein_name: str | None = None,
    organism: str | None = None,
) -> dict:
    return {
        "protein_name": protein_name or _hit_name(match.title),
        "organism": organism,
        "accession": _normalize_accession(match.accession),
        "identity_percent": match.identity_percent,
        "similarity_percent": match.similarity_percent,
        "query_coverage_percent": match.query_coverage_percent,
        "evalue": match.evalue,
        "database_source": "NCBI BLASTp against Swiss-Prot",
    }


def _meets_reliability_thresholds(match: BlastMatch) -> bool:
    return (
        match.identity_percent >= MIN_IDENTITY_PERCENT
        and match.query_coverage_percent >= MIN_QUERY_COVERAGE_PERCENT
        and match.evalue <= MAX_EVALUE
    )


def _functional_class(annotation: dict) -> tuple[str, str, str]:
    for ec_number in annotation.get("ec_numbers") or []:
        ec_class = ec_number.split(".", 1)[0]
        if ec_class in EC_CLASS_DETAILS:
            class_name, definition = EC_CLASS_DETAILS[ec_class]
            return (
                class_name,
                definition,
                f"UniProtKB/Swiss-Prot curated EC number {ec_number}.",
            )

    for keyword in annotation.get("keywords") or []:
        details = KEYWORD_CLASS_DETAILS.get(keyword.casefold())
        if details:
            class_name, definition = details
            return (
                class_name,
                definition,
                f"UniProtKB/Swiss-Prot curated keyword: {keyword}.",
            )

    return (
        "Other curated function",
        "A Swiss-Prot FUNCTION annotation exists but has no mapped EC class or supported functional keyword.",
        "UniProtKB/Swiss-Prot curated FUNCTION annotation.",
    )


def annotate_sequence(sequence: str) -> dict:
    normalized_sequence = re.sub(r"[^A-Z]", "", sequence.upper())
    query_length = len(normalized_sequence)
    if query_length < MIN_SEQUENCE_LENGTH:
        return {
            "status": "no_reliable_match",
            "functional_class": "Unclassified",
            "query_length": query_length,
            "message": (
                f"The extracted sequence has {query_length} residues; at least "
                f"{MIN_SEQUENCE_LENGTH} are required for a reliable homology search."
            ),
            "match": None,
        }
    if query_length > MAX_SEQUENCE_LENGTH:
        return {
            "status": "no_reliable_match",
            "functional_class": "Unclassified",
            "query_length": query_length,
            "message": (
                f"The extracted sequence has {query_length:,} residues; the remote "
                f"search limit is {MAX_SEQUENCE_LENGTH:,} residues."
            ),
            "match": None,
        }

    matches = run_blast_search(normalized_sequence)
    if not matches:
        return {
            "status": "no_reliable_match",
            "functional_class": "Unclassified",
            "query_length": query_length,
            "message": "NCBI BLAST found no Swiss-Prot matches for this sequence.",
            "match": None,
        }

    best_match = matches[0]
    reliable_matches = [
        match for match in matches if _meets_reliability_thresholds(match)
    ]
    if not reliable_matches:
        return {
            "status": "no_reliable_match",
            "functional_class": "Unclassified",
            "query_length": query_length,
            "message": (
                "No Swiss-Prot match met all reliability thresholds: at least "
                f"{MIN_IDENTITY_PERCENT:g}% identity, at least "
                f"{MIN_QUERY_COVERAGE_PERCENT:g}% query coverage, and E-value "
                f"no greater than {MAX_EVALUE:g}."
            ),
            "match": None,
            "best_candidate": _match_payload(best_match),
            "evidence": (
                f"Best candidate did not meet all thresholds: "
                f"{best_match.identity_percent:.1f}% identity, "
                f"{best_match.similarity_percent:.1f}% similarity, "
                f"{best_match.query_coverage_percent:.1f}% query coverage, "
                f"E-value {best_match.evalue:.2g}."
            ),
        }

    selected_match = reliable_matches[0]
    selected_annotation = None
    for candidate in reliable_matches[:MAX_ANNOTATION_LOOKUPS]:
        annotation = fetch_uniprot_annotation(candidate.accession)
        if annotation is None:
            continue
        if selected_annotation is None:
            selected_match = candidate
            selected_annotation = annotation
        if annotation.get("function"):
            selected_match = candidate
            selected_annotation = annotation
            break

    if selected_annotation is None:
        return {
            "status": "no_function_annotation",
            "functional_class": "Unclassified",
            "query_length": query_length,
            "message": (
                "Reliable sequence matches were found, but UniProt returned no "
                f"annotation records for the top {min(len(reliable_matches), MAX_ANNOTATION_LOOKUPS)} matches."
            ),
            "match": _match_payload(selected_match),
        }

    match_payload = _match_payload(
        selected_match,
        selected_annotation.get("protein_name"),
        selected_annotation.get("organism"),
    )
    function = selected_annotation.get("function")
    if not function:
        return {
            "status": "no_function_annotation",
            "functional_class": "Unclassified",
            "query_length": query_length,
            "message": (
                "Reliable sequence matches were found, but none of the retrieved "
                "UniProt records has a curated FUNCTION annotation to transfer."
            ),
            "match": match_payload,
            "database_source": "UniProtKB/Swiss-Prot",
        }

    functional_class, class_definition, class_basis = _functional_class(
        selected_annotation
    )
    return {
        "status": "annotated",
        "query_length": query_length,
        "functional_class": functional_class,
        "class_definition": class_definition,
        "class_basis": class_basis,
        "functional_annotation": function,
        "match": match_payload,
        "database_source": "UniProtKB/Swiss-Prot",
        "evidence": (
            f"The match passed thresholds of at least {MIN_IDENTITY_PERCENT:g}% identity, "
            f"at least {MIN_QUERY_COVERAGE_PERCENT:g}% query coverage, and E-value "
            f"no greater than {MAX_EVALUE:g}. Observed match: "
            f"{selected_match.identity_percent:.1f}% identity, "
            f"{selected_match.similarity_percent:.1f}% positive-scoring similarity, "
            f"{selected_match.query_coverage_percent:.1f}% query coverage, "
            f"E-value {selected_match.evalue:.2g}."
        ),
        "message": "A supported homolog annotation was found.",
    }


class BlastAnnotationManager:
    """Persistent result cache plus bounded background BLASTp searches."""

    def __init__(
        self,
        cache_database: Path,
        local_database: Path | None = None,
        annotation_function: Callable[[str], dict] = annotate_sequence,
        retry_attempts: int = 2,
    ):
        self.cache_database = Path(cache_database)
        self.local_database = Path(local_database) if local_database else None
        self.annotation_function = annotation_function
        self.retry_attempts = max(1, retry_attempts)
        self.jobs: dict[str, dict] = {}
        self.lock = Lock()
        self.cache_database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.cache_database)) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS blast_annotation_cache (
                        sequence_hash TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        result_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS blast_annotation_status ON blast_annotation_cache(status)"
                )

    @staticmethod
    def sequence_hash(sequence: str) -> str:
        normalized = re.sub(r"[^A-Z]", "", sequence.upper())
        return hashlib.sha256(normalized.encode("ascii")).hexdigest()

    def _read_cache(self, sequence_hash: str) -> dict | None:
        with closing(sqlite3.connect(self.cache_database)) as connection:
            row = connection.execute(
                "SELECT result_json FROM blast_annotation_cache WHERE sequence_hash = ?",
                (sequence_hash,),
            ).fetchone()
        if row:
            try:
                return json.loads(row[0])
            except json.JSONDecodeError:
                return None
        return None

    def _read_local_database(self, sequence_hash: str) -> dict | None:
        if not self.local_database or not self.local_database.is_file():
            return None
        if self.local_database.suffix.lower() in {".json", ".ndjson"}:
            try:
                data = json.loads(self.local_database.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    entry = data.get(sequence_hash)
                    return entry if isinstance(entry, dict) else None
            except (OSError, json.JSONDecodeError):
                return None
        try:
            with closing(sqlite3.connect(self.local_database)) as connection:
                row = connection.execute(
                    """
                    SELECT result_json
                    FROM blast_annotation_cache
                    WHERE sequence_hash = ?
                    """,
                    (sequence_hash,),
                ).fetchone()
            return json.loads(row[0]) if row else None
        except (sqlite3.Error, json.JSONDecodeError):
            return None

    def _write_cache(self, sequence_hash: str, result: dict) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status = result.get("status", "unknown")
        if status in {"service_error", "unknown"}:
            return
        with closing(sqlite3.connect(self.cache_database)) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO blast_annotation_cache
                        (sequence_hash, status, result_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(sequence_hash) DO UPDATE SET
                        status = excluded.status,
                        result_json = excluded.result_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        sequence_hash,
                        status,
                        json.dumps(result, allow_nan=False),
                        now,
                        now,
                    ),
                )

    def submit(self, protein_id: str, chain_id: str, sequence: str) -> str:
        normalized = re.sub(r"[^A-Z]", "", sequence.upper())
        sequence_hash = self.sequence_hash(normalized)
        job_id = f"{sequence_hash}:{chain_id}"
        cached = self._read_cache(sequence_hash)
        if cached is None:
            cached = self._read_local_database(sequence_hash)
            if cached is not None:
                self._write_cache(sequence_hash, cached)

        with self.lock:
            existing = self.jobs.get(job_id)
            if existing:
                return job_id
            if cached is not None:
                self.jobs[job_id] = {
                    "status": "completed",
                    "protein_id": protein_id,
                    "chain_id": chain_id,
                    "sequence_hash": sequence_hash,
                    "result": cached,
                    "attempt": 1,
                }
                return job_id
            self.jobs[job_id] = {
                "status": "queued",
                "protein_id": protein_id,
                "chain_id": chain_id,
                "sequence_hash": sequence_hash,
                "attempt": 0,
            }

        thread = Thread(
            target=self._run,
            args=(job_id, normalized),
            name=f"blast-{job_id[:12]}",
            daemon=True,
        )
        thread.start()
        return job_id

    def get(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            return dict(job)

    def _run(self, job_id: str, sequence: str) -> None:
        sequence_hash = self.sequence_hash(sequence)
        for attempt in range(1, self.retry_attempts + 1):
            with self.lock:
                if job_id in self.jobs:
                    self.jobs[job_id]["status"] = "running"
                    self.jobs[job_id]["attempt"] = attempt
            try:
                result = self.annotation_function(sequence)
                if not isinstance(result, dict):
                    raise SequenceAnnotationError(
                        "The annotation service returned an invalid result."
                    )
                result = dict(result)
                result["chain_id"] = self.jobs[job_id]["chain_id"]
                result["sequence_hash"] = sequence_hash
                result["attempt"] = attempt
                self._write_cache(sequence_hash, result)
                with self.lock:
                    self.jobs[job_id]["status"] = "completed"
                    self.jobs[job_id]["result"] = result
                return
            except (SequenceAnnotationError, OSError, TimeoutError) as exc:
                if attempt < self.retry_attempts:
                    time.sleep(min(5 * attempt, 15))
                    continue
                result = {
                    "status": "service_error",
                    "functional_class": "Unclassified",
                    "chain_id": self.jobs[job_id]["chain_id"],
                    "sequence_hash": sequence_hash,
                    "attempt": attempt,
                    "message": str(exc),
                }
                self._write_cache(sequence_hash, result)
                with self.lock:
                    self.jobs[job_id]["status"] = "completed"
                    self.jobs[job_id]["result"] = result
                return
