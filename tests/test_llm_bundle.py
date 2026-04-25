import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integrations.llm_bundle import merge_ml_and_kb, run_parallel_independent  # noqa: E402


def test_merge_shape():
    out = merge_ml_and_kb(
        {"risk_level": "MEDIUM", "signals": {"phishing_score": 0.5}},
        {"library_version": "1.0.0", "matched_patterns": [], "config_id": "x"},
    )
    assert "meta" in out and "ml_risk" in out and "pattern_knowledge" in out
    assert out["ml_risk"]["payload"]["risk_level"] == "MEDIUM"
    assert out["pattern_knowledge"]["library_version"] == "1.0.0"


def test_parallel_uses_independent_fns():
    def fake_ml(t: str) -> dict:
        return {"t": t, "m": 1}

    r = run_parallel_independent(
        "hello",
        fake_ml,
        use_corpus=False,
    )
    assert r["ml_risk"]["payload"]["m"] == 1
    assert "pattern_knowledge" in r
