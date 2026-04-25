"""Build the LLM-facing JSON packet (focusedlibrary.md §15)."""

from __future__ import annotations

from typing import Any

from fraud_library.types import PatternScoringResult


def _template_fill(pattern: dict[str, Any], r: PatternScoringResult) -> str:
    tpl = str(pattern.get("explanation_template", ""))
    if not tpl:
        return f"Matched pattern {r.pattern_name}."
    return tpl


def merge_cohort_boost(
    summary: dict[str, Any],
    ccfg: dict[str, Any],
) -> tuple[float, str | None]:
    """
    If labeled neighbors in the project corpus are mostly smishing, return a small score bump
    for pattern confidence (RAG-style cohort evidence).
    """
    n = int(summary.get("n", 0) or 0)
    if n <= 0:
        return 0.0, None
    need_n = int(ccfg.get("min_cohort_size_for_boost", 3))
    frac = float(ccfg.get("min_cohort_smishing_fraction", 0.6))
    boost = float(ccfg.get("smishing_cohort_score_boost", 0.0))
    if boost <= 0 or n < need_n:
        return 0.0, None
    smf = float(summary.get("smishing_fraction", 0) or 0.0)
    if smf < frac:
        return 0.0, None
    note = f"Corpus smishing neighbors: n={n}, smishing_fraction={round(smf, 2)}; applied_boost={boost}"
    return min(boost, 0.15), note


def build_packet(
    results: list[PatternScoringResult],
    patterns_by_id: dict[str, dict[str, Any]],
    config: dict[str, Any],
    *,
    cohort_score_boost: float = 0.0,
    cohort_note: str | None = None,
) -> dict[str, Any]:
    scfg = (config or {}).get("scoring", {})
    dec = (config or {}).get("decision", {})
    max_p = int(scfg.get("max_patterns_in_packet", 5))
    hi = float(dec.get("high_threshold", 0.62))
    med = float(dec.get("medium_threshold", 0.35))

    ranked = [r for r in results if r.required_met and not r.disqualified and r.net_after_contradiction > 0.0]
    ranked.sort(key=lambda x: -x.net_after_contradiction)
    top = ranked[:max_p]

    matched: list[dict[str, Any]] = []
    boost = float(cohort_score_boost or 0.0)
    for r in top:
        pat = patterns_by_id.get(r.pattern_id, {})
        expl = _template_fill(pat, r)
        weak_ev = r.weakening_matched or []
        if not weak_ev:
            weak_l = ["none"]
        else:
            weak_l = weak_ev
        core = min(1.0, float(r.net_after_contradiction) + boost)
        matched.append(
            {
                "pattern_id": r.pattern_id,
                "pattern_name": r.pattern_name,
                "match_score": round(float(core), 4),
                "confidence": round(float(core), 4),
                "base_score": round(float(r.net_after_contradiction), 4),
                "cohort_boost_applied": round(boost, 4) if boost else 0.0,
                "supporting_evidence": r.supporting_matched,
                "weakening_evidence": weak_l,
                "explanation": expl,
                "recommended_action": pat.get("recommended_action", "warn"),
            }
        )

    best = matched[0]["match_score"] if matched else 0.0
    if best >= hi:
        overall = "high"
        hint = "warn_or_block"
    elif best >= med:
        overall = "medium"
        hint = "warn_or_hold"
    else:
        overall = "low"
        hint = "allow_or_warn"

    if matched and str(matched[0].get("recommended_action", "")).startswith("warn_or_block") and best >= med:
        hint = "warn_or_block"

    summary = "No strong scam-pattern match under current evidence."
    if matched:
        summary = (
            f"Top pattern: {matched[0]['pattern_name']} (score {matched[0]['match_score']})."
        )
        if boost and cohort_note:
            summary = f"{summary} {cohort_note}"

    ccfg = (config or {}).get("contradiction", {})
    if ranked and any(r.weakening_matched for r in ranked[:1]):
        top_con = [f"Weakening evidence present: {', '.join(ranked[0].weakening_matched)}"]
    else:
        top_con = []

    return {
        "matched_patterns": matched,
        "overall_pattern_risk": overall,
        "top_contradictions": top_con,
        "decision_hint": hint,
        "summary_reason": summary,
    }
