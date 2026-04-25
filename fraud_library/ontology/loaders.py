from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PATTERNS_PATH = Path(__file__).resolve().parent / "patterns.json"


def load_pattern_library(path: Path | None = None) -> dict[str, Any]:
    p = path or PATTERNS_PATH
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def get_active_patterns(library: dict[str, Any], *, include_draft: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for pat in library.get("patterns", []):
        st = str(pat.get("status", "active")).lower()
        if st == "active":
            out.append(pat)
        elif st == "draft" and include_draft:
            out.append(pat)
    return out
