"""Typed structures for the fraud pattern library."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Direction = Literal["supports_fraud", "weakens_fraud", "neutral"]


@dataclass
class EvidenceAtom:
    """Single normalized fact for pattern matching (see focusedlibrary.md §10)."""

    evidence_type: str
    source: str
    value: bool | str | float
    confidence: float
    strength: Literal["low", "medium", "high"] = "medium"
    direction: Direction = "neutral"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_type": self.evidence_type,
            "source": self.source,
            "value": self.value,
            "confidence": self.confidence,
            "strength": self.strength,
            "direction": self.direction,
            "notes": self.notes,
        }


@dataclass
class PatternScoringResult:
    pattern_id: str
    pattern_name: str
    match_score: float
    required_met: bool
    disqualified: bool
    supporting_matched: list[str] = field(default_factory=list)
    required_matched: list[str] = field(default_factory=list)
    required_missing: list[str] = field(default_factory=list)
    weakening_matched: list[str] = field(default_factory=list)
    disqualify_matched: list[str] = field(default_factory=list)
    net_before_contradiction: float = 0.0
    net_after_contradiction: float = 0.0
