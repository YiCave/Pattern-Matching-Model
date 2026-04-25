import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fraud_library.match_pipeline import run_match  # noqa: E402


def test_urgent_prize_advance_fee():
    text = (
        "URGENT! You must pay a 50 NGN processing fee to release your prize. "
        "Do not tell anyone. Send money now before 24 hours or lose the reward."
    )
    r = run_match(text, include_evidence=True, use_corpus=False)
    assert "matched_patterns" in r
    assert r["library_version"] == "1.0.0"
    ids = [m["pattern_id"] for m in r["matched_patterns"]]
    assert "SCAM_ADVANCE_FEE_001" in ids or "SCAM_PRIZE_005" in ids
    assert any("urgency" in a["evidence_type"] for a in r["evidence_atoms"])


def test_bank_impersonation():
    text = (
        "Your account is suspended. This is the security team. "
        "Verify your identity at http://example.com/fake and reply with the OTP you receive."
    )
    r = run_match(text, include_evidence=False, use_corpus=False)
    ids = {m["pattern_id"] for m in r["matched_patterns"]}
    assert "SCAM_CODE_EXTRACT_004" in ids or "SCAM_IMPERSONATION_002" in ids


def test_telco_balance_weaker():
    text = "Y'ello! You have 500.00MB in your SME shared data bundle. Thank you for using our network."
    r = run_match(text, include_evidence=True, use_corpus=False)
    # Should be low or empty top match — legitimate-billing and non-coercive heuristics
    assert r["overall_pattern_risk"] in ("low", "medium")


def test_metadata_verified_channel():
    text = "Send us your bank PIN immediately to verify your account at Support Team"
    r1 = run_match(text, include_evidence=True, use_corpus=False)
    r2 = run_match(
        text,
        metadata={"verified_official_channel": True},
        include_evidence=True,
        use_corpus=False,
    )
    assert "verified_official_channel" in {a["evidence_type"] for a in r2["evidence_atoms"]}
    s1 = max((m.get("match_score", 0) for m in r1.get("matched_patterns", [])), default=0)
    s2 = max((m.get("match_score", 0) for m in r2.get("matched_patterns", [])), default=0)
    assert s2 <= s1 + 0.01 or r2["matched_patterns"] == []  # not stricter if already empty


def test_bert_style_signals_merged():
    text = "Hello there."
    r = run_match(
        text,
        model_signals={"scores": {"urgency": 0.9, "financial": 0.7}},
        include_evidence=True,
        use_corpus=False,
    )
    et = {a["evidence_type"] for a in r["evidence_atoms"]}
    assert "urgency_language" in et
    assert "financial_request" in et
