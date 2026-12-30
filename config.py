from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parent


class Config:
    TEMPLATES_AUTO_RELOAD = True
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    PDB_MAX_CONTENT_LENGTH = 10 * 1024 * 1024
    BLAST_CACHE_DATABASE = BASE_DIR / "instance" / "blast_annotation.sqlite3"
    BLAST_LOCAL_DATABASE = (
        Path(os.environ["BLAST_LOCAL_DATABASE"])
        if os.environ.get("BLAST_LOCAL_DATABASE")
        else None
    )
