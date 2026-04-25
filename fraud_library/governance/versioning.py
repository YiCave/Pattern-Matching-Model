from __future__ import annotations

import hashlib
from pathlib import Path

from fraud_library.ontology import loaders

def ontology_fingerprint(patterns_path: Path | None = None) -> str:
    """Short hash of patterns file for cache busting and audit logging."""
    p = patterns_path or loaders.PATTERNS_PATH
    if not p.is_file():
        return "missing"
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]
