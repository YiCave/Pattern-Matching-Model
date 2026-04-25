import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fraud_library.match_pipeline import run_match  # noqa: E402


def test_dataset_neighbors_from_jsonl(tmp_path):
    p = tmp_path / "mini.jsonl"
    rows = [
        {"id": "a1", "text": "WINNER claim your cash prize call 0900 now urgent", "source": "x", "spam": 1, "smishing": 1},
        {"id": "a2", "text": "You have won a free gift click link to claim reward today", "source": "x", "spam": 1, "smishing": 1},
        {"id": "b1", "text": "Your balance is 500 ngn thank you for using our service", "source": "x", "spam": 0, "smishing": 0},
    ]
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    q = "URGENT you have WON a prize claim cash reward call now"
    out = run_match(q, corpus_path=p, use_corpus=True)
    assert "dataset_anchors" in out
    assert len(out["dataset_anchors"]["neighbors"]) >= 1
    top = out["dataset_anchors"]["neighbors"][0]
    assert "similarity" in top and "text_preview" in top
