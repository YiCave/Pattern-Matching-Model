"""
Load a JSONL corpus built by knowledge_base/scripts/build_sms_corpus.py and retrieve labeled neighbors
by token Jaccard similarity (no extra ML deps; optional later: embeddings).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# `knowledge_base/` (package root is two levels up: ingest -> fraud_library -> knowledge_base)
KB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = KB_ROOT / "data" / "sms_corpus.jsonl"

_TOKEN = re.compile(r"[a-z0-9@#+]{2,}")


@dataclass(frozen=True)
class CorpusLine:
    line_id: str
    text: str
    source: str
    spam: int
    smishing: int
    token_set: frozenset[str]

    @staticmethod
    def from_obj(obj: dict[str, Any]) -> CorpusLine:
        text = (obj.get("text") or "").strip()
        return CorpusLine(
            line_id=str(obj.get("id", "")),
            text=text,
            source=str(obj.get("source", "unknown")),
            spam=int(obj.get("spam", 0) or 0),
            smishing=int(obj.get("smishing", 0) or 0),
            token_set=frozenset(_TOKEN.findall(text.lower())),
        )


def _tokens(s: str) -> set[str]:
    return set(_TOKEN.findall(s.lower()))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


class LabeledSMSCorpus:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._rows: list[CorpusLine] = []
        self._inverted: dict[str, list[int]] = {}
        self._loaded: bool = False
        self.error: str | None = None

    def _index_row(self, idx: int, token_set: frozenset[str]) -> None:
        for t in token_set:
            self._inverted.setdefault(t, []).append(idx)

    def _ensure(self) -> None:
        if self._loaded or self.path is None:
            return
        p = self.path
        if not p.is_file():
            self.error = f"corpus file missing: {p}"
            self._loaded = True
            return
        try:
            with p.open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    cl = CorpusLine.from_obj(obj)
                    self._index_row(len(self._rows), cl.token_set)
                    self._rows.append(cl)
        except OSError as e:
            self.error = str(e)
        self._loaded = True

    def is_available(self) -> bool:
        self._ensure()
        return not self.error and bool(self._rows)

    def neighbors(
        self,
        query: str,
        k: int = 5,
        min_similarity: float = 0.08,
    ) -> list[dict[str, Any]]:
        self._ensure()
        out: list[tuple[float, CorpusLine]] = []
        if self.error or not self._rows:
            return []
        q = _tokens(query)
        if not q:
            return []
        # Candidate rows sharing at least one token with the query
        cands: set[int] = set()
        for t in q:
            for idx in self._inverted.get(t, ()):
                cands.add(int(idx))
        if not cands:
            return []
        if len(cands) > 15000:
            qf = q
            cands = {i for i in cands if len(qf & set(self._rows[i].token_set)) >= 2} or cands
        for i in cands:
            r = self._rows[i]
            if r.text == query:
                continue
            sim = jaccard(q, set(r.token_set))
            if sim < min_similarity:
                continue
            out.append((sim, r))
        out.sort(key=lambda x: -x[0])
        res: list[dict[str, Any]] = []
        for sim, r in out[:k]:
            preview = r.text if len(r.text) <= 280 else r.text[:277] + "..."
            res.append(
                {
                    "id": r.line_id,
                    "source": r.source,
                    "spam": r.spam,
                    "smishing": r.smishing,
                    "similarity": round(float(sim), 4),
                    "text_preview": preview,
                }
            )
        return res

    @staticmethod
    def summarize(neighbors: list[dict[str, Any]]) -> dict[str, float | int]:
        if not neighbors:
            return {"n": 0, "smishing_fraction": 0.0, "spam_fraction": 0.0, "max_similarity": 0.0}
        n = len(neighbors)
        sm = sum(1 for x in neighbors if int(x.get("smishing", 0)) == 1)
        sp = sum(1 for x in neighbors if int(x.get("spam", 0)) == 1)
        mx = max((float(x.get("similarity", 0) or 0) for x in neighbors), default=0.0)
        return {
            "n": n,
            "smishing_fraction": sm / n,
            "spam_fraction": sp / n,
            "max_similarity": float(mx),
        }
