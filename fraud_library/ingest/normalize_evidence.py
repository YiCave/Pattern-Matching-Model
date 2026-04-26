"""
Convert raw text + optional BERT/FinBERT signal dicts into EvidenceAtom list.
Heuristics are intentionally conservative; high-confidence model signals can override/extend.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fraud_library.types import EvidenceAtom, Direction

_VOCAB_PATH = Path(__file__).resolve().parent.parent / "ontology" / "evidence_vocabulary.json"


def _strength_for_conf(c: float) -> str:
    if c >= 0.8:
        return "high"
    if c >= 0.45:
        return "medium"
    return "low"


def _heuristic_atoms(text: str) -> list[EvidenceAtom]:
    t = text.lower()
    atoms: list[EvidenceAtom] = []

    def add(etype: str, conf: float, direction: Direction, note: str) -> None:
        atoms.append(
            EvidenceAtom(
                evidence_type=etype,
                source="heuristic",
                value=True,
                confidence=conf,
                strength=_strength_for_conf(conf),  # type: ignore[arg-type]
                direction=direction,
                notes=note,
            )
        )

    # Urgency
    if re.search(
        r"\b(urgent|immediately|right now|24 hour|act now|within \d+ (hour|min)|expires?|"
        r"last chance|time limit|hurry|do not delay|asap)\b",
        t,
    ):
        add("urgency_language", 0.75, "supports_fraud", "Deadline/urgency phrasing")

    # Financial ask
    if re.search(
        r"\b(pay|payment|send money|transfer|remit|fee|charge|debit|credit)\b", t
    ) and re.search(
        r"(\$|£|€|ngn|rm|ringgit|cent|dollar|euro|pound|settle|amount)", t
    ):
        add("financial_request", 0.65, "supports_fraud", "Monetary or payment language")

    # Future benefit / win
    if re.search(
        r"\b(won|winner|prize|reward|bonus|unlocked|claim your|redeem|free gift|"
        r"congratulations|selected you)\b",
        t,
    ):
        add("future_benefit_claim", 0.6, "supports_fraud", "Reward or benefit promise")
        add("prize_lottery_framing", 0.5, "supports_fraud", "Prize/lottery phrasing")
        add("reward_promise", 0.55, "supports_fraud", "Generic reward phrasing")

    # Refund / reversal
    if re.search(
        r"\b(refund|reversal|wrong deposit|overpayment|reversed transaction|"
        r"return the (money|funds|amount))\b",
        t,
    ):
        add("refund_reversal_framing", 0.7, "supports_fraud", "Refund or reversal story")

    # Code / PIN / OTP
    if re.search(
        r"\b(otp|one[- ]?time|pin( code)?|cvv|security code|authentication code|"
        r"reply (with )?(the )?code|send (us|me) (the )?code|verify (with )?code)\b",
        t,
    ):
        add("code_extraction_attempt", 0.8, "supports_fraud", "Requests codes or secrets")
    if (
        re.search(r"\b(verify|verification|confirm your identity|security check)\b", t)
        and re.search(r"(click|link|url|http)", t)
    ) or re.search(r"\b(verify|confirm) (now|immediately|account)\b", t):
        add("verification_request", 0.6, "supports_fraud", "Verification pressure")

    # Authority / bank / support
    if re.search(
        r"\b(bank|support team|customer care|helpline|fraud (team|alerts?)|"
        r"security (team|centre|center)|wallet team|service desk|"
        r"unusual activity|account (locked|suspended|blocked)|been temporarily|our (account|system))\b",
        t,
    ):
        add("authority_language", 0.55, "supports_fraud", "Institution/support wording")
    if re.search(
        r"\b(your (bank|account) (has|is|will|may)|official (notice|message)|suspended|locked|blocked)\b",
        t,
    ):
        add("impersonation_framing", 0.65, "supports_fraud", "Account status framing")
        add("account_recovery_pressure", 0.5, "supports_fraud", "Account problem framing")
    if re.search(r"\b(helpdesk|24/7 support|our agent)\b", t) or re.search(
        r"(this is (a )?message from|we are the .* team)", t
    ):
        add("support_impersonation", 0.55, "supports_fraud", "Support/helpdesk framing")

    # Delivery
    if re.search(
        r"\b(delivery|courier|parcel|package|dhl|fedex|pos laju|customs fee|held at hub)\b", t
    ):
        add("delivery_impersonation", 0.5, "supports_fraud", "Courier/parcel pretext")

    # Secrecy
    if re.search(
        r"\b(do not tell|keep this (secret|confidential)|don't share|no one must know)\b", t
    ):
        add("secrecy_pressure", 0.7, "supports_fraud", "Secrecy instruction")

    # Threat
    if re.search(
        r"\b(legal action|police|arrest|sue|blacklist|close your account|deactivate|"
        r"if you (fail|refuse) to)\b",
        t,
    ):
        add("threat_language", 0.55, "supports_fraud", "Consequence or threat phrasing")

    # Emotional
    if re.search(
        r"\b(i need your help|please help (me|my)|hospital|surgery|emergency at home)\b", t
    ):
        add("emotional_manipulation", 0.5, "supports_fraud", "Emotional pressure patterns")

    # URL / handoff
    if re.search(r"https?://|www\.", t) or re.search(r"\b(click (the|this) link|short (url|link))\b", t):
        add("payment_instruction_deception", 0.4, "supports_fraud", "Link/URL present (context-dependent)")

    # Weakening: structured telco/statement tone (no demand)
    if re.search(
        r"\b(y'ello!|dear customer|dear globacom|dear mtn|amount: ngn|avail bal|"
        r"this is a service message|to cancel reply)\b",
        t,
    ):
        add("legitimate_billing_tone", 0.45, "weakens_fraud", "Template/balance notification tone")
    if re.search(
        r"\b(thank you for (using|choosing|your)|have a (nice|great) day|"
        r"this message is for your information only)\b",
        t,
    ) and not re.search(r"\b(click|pay now|send (money|the code|otp)|verify now)\b", t):
        add("non_coercive_language", 0.4, "weakens_fraud", "Polite/informational phrasing")
    if re.search(
        r"\b(t&c|terms and conditions|valid for|standard (rate|charge)|"
        r"to stop (reply|send)|cancel subscription)\b",
        t,
    ):
        add("transparent_process", 0.4, "weakens_fraud", "Mentions of terms, rates, or opt-out flow")

    return atoms


def _merge_by_type(atoms: list[EvidenceAtom]) -> list[EvidenceAtom]:
    """Keep highest confidence per evidence_type."""
    by: dict[str, EvidenceAtom] = {}
    for a in atoms:
        cur = by.get(a.evidence_type)
        if cur is None or a.confidence > cur.confidence:
            by[a.evidence_type] = a
    return list(by.values())


def _resolve_evidence_type(lkey: str, alias_map: dict[str, str], allowed: set[str]) -> str | None:
    if lkey in allowed:
        return lkey
    if lkey in alias_map and alias_map[lkey] in allowed:
        return alias_map[lkey]
    if lkey in alias_map:
        return alias_map[lkey] if alias_map[lkey] in allowed else None
    return lkey if lkey in allowed else None


def _atoms_from_flat_scores(
    d: dict[str, Any],
    alias_map: dict[str, str],
    allowed: set[str],
    *,
    skip_nested: bool = False,
) -> list[EvidenceAtom]:
    out: list[EvidenceAtom] = []
    for key, val in d.items():
        if skip_nested and isinstance(val, (dict, list)):
            continue
        lkey = str(key).lower().replace(" ", "_")
        etype = _resolve_evidence_type(lkey, alias_map, allowed)
        if etype is None or etype not in allowed:
            continue
        if isinstance(val, bool) and val:
            out.append(
                EvidenceAtom(
                    evidence_type=etype,
                    source="bert_model",
                    value=True,
                    confidence=0.85,
                    strength="high",
                    direction="supports_fraud" if "weak" not in lkey and "weaken" not in lkey else "weakens_fraud",
                    notes=f"Signal {key}",
                )
            )
        elif isinstance(val, (int, float)) and 0.0 <= float(val) <= 1.0:
            conf = float(val)
            if conf < 0.2:
                continue
            direction: Direction = "supports_fraud" if conf >= 0.5 else "neutral"
            if "toxic" in lkey and conf > 0.5:
                direction = "supports_fraud"
            out.append(
                EvidenceAtom(
                    evidence_type=etype,
                    source="bert_model",
                    value=conf,
                    confidence=conf,
                    strength=_strength_for_conf(conf),  # type: ignore[arg-type]
                    direction=direction,
                    notes=f"Score {key}={val}",
                )
            )
    return out


def _flatten_model_signals(signals: dict[str, Any], alias_map: dict[str, str], allowed: set[str]) -> list[EvidenceAtom]:
    """Merge top-level, scores, and flags into atoms."""
    merged: dict[str, Any] = {}
    for k, v in signals.items():
        if k in ("scores", "flags") and isinstance(v, dict):
            merged.update(v)
    for k, v in signals.items():
        if k not in ("scores", "flags", "probs", "details") and not isinstance(v, (dict, list)):
            merged[k] = v
    return _atoms_from_flat_scores(merged, alias_map, allowed, skip_nested=False)


def _atoms_from_metadata(metadata: dict[str, Any] | None) -> list[EvidenceAtom]:
    if not metadata:
        return []
    if metadata.get("verified_official_channel") is True:
        return [
            EvidenceAtom(
                evidence_type="verified_official_channel",
                source="metadata",
                value=True,
                confidence=0.9,
                strength="high",
                direction="weakens_fraud",
                notes="Sender/channel marked verified in metadata",
            )
        ]
    return []


def normalize_evidence(
    raw_text: str,
    model_signals: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[EvidenceAtom]:
    """
    Build merged evidence atoms. Unknown evidence_type values from heuristics are still emitted;
    the scorer only uses types referenced in pattern JSON.
    """
    with _VOCAB_PATH.open(encoding="utf-8") as f:
        vocab_doc = json.load(f)
    allowed: set[str] = set(vocab_doc.get("evidence_types", []))
    alias_map: dict[str, str] = {k: v for k, v in vocab_doc.get("signal_aliases", {}).items()}

    atoms: list[EvidenceAtom] = []
    for a in _heuristic_atoms(raw_text or ""):
        if a.evidence_type in allowed:
            atoms.append(a)
    if model_signals:
        atoms.extend(_flatten_model_signals(model_signals, alias_map, allowed))
    atoms.extend(a for a in _atoms_from_metadata(metadata) if a.evidence_type in allowed)

    return _merge_by_type(atoms)
