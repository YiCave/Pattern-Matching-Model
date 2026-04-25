"""
Score each pattern against evidence atoms. Deterministic, tunable from pattern JSON + global config.
"""

from __future__ import annotations

from typing import Any

from fraud_library.types import EvidenceAtom, PatternScoringResult

DEFAULT_LOGIC = {
    "min_required_cues_satisfied": 1,
    "supporting_match_boost": 0.12,
    "weakening_match_penalty": 0.18,
}


def _by_type(
    atoms: list[EvidenceAtom], *, direction: str | None = None
) -> dict[str, float]:
    m: dict[str, float] = {}
    for a in atoms:
        if direction is not None and a.direction != direction:
            continue
        m[a.evidence_type] = max(m.get(a.evidence_type, 0.0), float(a.confidence))
    return m


def _hit(cue: str, m: dict[str, float], floor: float) -> tuple[bool, float]:
    if cue not in m:
        return False, 0.0
    conf = m[cue]
    return (conf >= floor, conf if conf >= floor else 0.0)


def score_pattern(
    pattern: dict[str, Any],
    atoms: list[EvidenceAtom],
    config: dict[str, Any],
) -> PatternScoringResult:
    scfg = (config or {}).get("scoring", {})
    floor = float(scfg.get("min_confidence_for_cue", 0.25))
    dq_floor = float(scfg.get("disqualify_confidence_floor", 0.35))
    base_req = float(scfg.get("required_base_score", 0.25))
    def_sup = float(scfg.get("default_supporting_match_boost", 0.12))
    def_w = float(scfg.get("default_weakening_match_penalty", 0.18))

    logic = {**DEFAULT_LOGIC, **(pattern.get("confidence_logic") or {})}
    min_req = int(logic.get("min_required_cues_satisfied", 1))
    if min_req < 0:
        min_req = 0
    sup_b = float(logic.get("supporting_match_boost", def_sup))
    we_b = float(logic.get("weakening_match_penalty", def_w))

    # For fraud-matching, use all atoms with a confidence; direction splits supporting vs weakening.
    all_by = _by_type(atoms, direction=None)

    disq = list(pattern.get("disqualifying_cues", []))
    for d in disq:
        ok, conf = _hit(d, all_by, dq_floor)
        if ok:
            return PatternScoringResult(
                pattern_id=pattern["pattern_id"],
                pattern_name=pattern.get("pattern_name", ""),
                match_score=0.0,
                required_met=False,
                disqualified=True,
                disqualify_matched=[d],
                net_before_contradiction=0.0,
                net_after_contradiction=0.0,
            )

    required = list(pattern.get("required_cues", []))
    req_hits: list[str] = []
    for r in required:
        ok, _ = _hit(r, all_by, floor)
        if ok:
            req_hits.append(r)
    if not required:
        required_met = True
    else:
        need = min(min_req, len(required)) if min_req else len(required)
        required_met = len(req_hits) >= need

    required_missing = [r for r in required if r not in set(req_hits)]

    if not required_met:
        return PatternScoringResult(
            pattern_id=pattern["pattern_id"],
            pattern_name=pattern.get("pattern_name", ""),
            match_score=0.0,
            required_met=False,
            disqualified=False,
            required_matched=req_hits,
            required_missing=required_missing,
            net_before_contradiction=0.0,
            net_after_contradiction=0.0,
        )

    sup_list = list(pattern.get("supporting_cues", []))
    weak_list = list(pattern.get("weakening_cues", []))

    def _is_weakening_cue(etype: str) -> bool:
        always = {
            "legitimate_billing_tone",
            "transparent_process",
            "non_coercive_language",
            "structured_service_layout",
            "verified_official_channel",
        }
        if etype in always:
            return True
        for a in atoms:
            if a.evidence_type == etype and a.direction == "weakens_fraud" and a.confidence >= floor:
                return True
        return False

    supporting_matched: list[str] = []
    for s in sup_list:
        ok, _ = _hit(s, all_by, floor)
        if ok:
            supporting_matched.append(s)

    weakening_matched: list[str] = []
    for w in weak_list:
        ok, conf = _hit(w, all_by, floor)
        if not ok:
            continue
        if _is_weakening_cue(w):
            weakening_matched.append(w)

    sup_val = 0.0
    for s in supporting_matched:
        c = all_by.get(s) or 0.0
        sup_val += sup_b * min(1.0, c)

    weak_val = 0.0
    for w in weakening_matched:
        c = all_by.get(w) or 0.0
        weak_val += we_b * min(1.0, c)

    raw = base_req + sup_val - weak_val
    if raw < 0.0:
        raw = 0.0
    if raw > 1.0:
        raw = 1.0

    return PatternScoringResult(
        pattern_id=pattern["pattern_id"],
        pattern_name=pattern.get("pattern_name", ""),
        match_score=raw,
        required_met=True,
        disqualified=False,
        supporting_matched=supporting_matched,
        required_matched=req_hits,
        required_missing=required_missing,
        weakening_matched=weakening_matched,
        net_before_contradiction=raw,
        net_after_contradiction=raw,
    )
