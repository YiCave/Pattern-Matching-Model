"""
Candidate pattern retrieval. Default: cheap keyword overlap + limit.
Optional embedding path can be added later (see config retrieval.embedding).
"""

from __future__ import annotations

import re
from typing import Any

from fraud_library.types import EvidenceAtom

_TOKEN = re.compile(r"[a-z0-9#+]{2,}")


def _text_tokens(s: str) -> set[str]:
    return set(_TOKEN.findall(s.lower()))


def _pattern_keywords(p: dict[str, Any]) -> set[str]:
    words: set[str] = set()
    for f in (
        p.get("pattern_name", ""),
        p.get("description", ""),
        p.get("core_logic", ""),
    ):
        words |= _text_tokens(str(f))
    for ph in p.get("example_phrases", []):
        words |= _text_tokens(str(ph))
    for cue in (
        p.get("required_cues", [])
        + p.get("supporting_cues", [])
        + p.get("weakening_cues", [])
    ):
        words |= set(str(cue).replace("_", " ").lower().split())
    return words


def retrieve_candidates(
    raw_text: str,
    evidence_atoms: list[EvidenceAtom],
    patterns: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    rcfg = (config or {}).get("retrieval", {})
    max_c = int(rcfg.get("max_candidates", 32))
    prefilter = bool(rcfg.get("keyword_prefilter", True))

    if (not prefilter) or (len(patterns) <= max_c):
        return list(patterns)

    text_t = _text_tokens(raw_text)
    for a in evidence_atoms:
        if a.notes:
            text_t |= _text_tokens(a.notes)
        text_t.add(a.evidence_type.replace("_", " "))

    scored: list[tuple[float, dict[str, Any]]] = []
    for p in patterns:
        pk = _pattern_keywords(p)
        if not pk or not text_t:
            overlap = 0.0
        else:
            inter = len(text_t & pk)
            union = len(text_t | pk) or 1
            overlap = inter / union
        scored.append((overlap, p))

    scored.sort(key=lambda x: -x[0])
    return [p for _, p in scored[:max_c]]
