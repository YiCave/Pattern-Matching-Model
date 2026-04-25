"""
Adjust pattern scores for contradiction / weakening dominance (focusedlibrary.md §12).
"""

from __future__ import annotations

from typing import Any

from fraud_library.types import PatternScoringResult


def apply_contradiction(
    results: list[PatternScoringResult],
    config: dict[str, Any],
) -> list[PatternScoringResult]:
    ccfg = (config or {}).get("contradiction", {})
    factor = float(ccfg.get("weaken_vs_support_factor", 0.85))

    out: list[PatternScoringResult] = []
    for r in results:
        if r.disqualified or not r.required_met:
            r.net_after_contradiction = 0.0
            out.append(r)
            continue
        weak_component = 0.15 * len(r.weakening_matched) * factor
        net = r.match_score - weak_component
        if net < 0.0:
            net = 0.0
        r.net_before_contradiction = r.match_score
        r.net_after_contradiction = net
        r.match_score = net
        out.append(r)
    return out
