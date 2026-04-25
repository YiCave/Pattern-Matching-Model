"""
Merge independent ML stack output and knowledge-base output into one LLM-facing document.

No shared scoring between the two; this module only assembles JSON (Approach A).
"""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from fraud_library.match_pipeline import run_match


def merge_ml_and_kb(
    ml_payload: dict[str, Any],
    kb_payload: dict[str, Any],
    *,
    context: Optional[dict[str, Any]] = None,
    correlation_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Combine two already-computed result dicts. Does not re-run any models.

    - ml_payload: typically the dict behind ScoreResponse (or trimmed).
    - kb_payload: return value of run_match(...).
    """
    cid = correlation_id or str(uuid.uuid4())
    meta: dict[str, Any] = {
        "correlation_id": cid,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "integration_mode": "independent_merge",
    }
    if context:
        meta["request_context"] = context

    return {
        "meta": meta,
        "ml_risk": {
            "source": "neural_and_semantic_stack",
            "payload": ml_payload,
        },
        "pattern_knowledge": {
            "source": "fraud_pattern_knowledge_base",
            "library_version": kb_payload.get("library_version"),
            "ontology_fingerprint": kb_payload.get("ontology_fingerprint"),
            "payload": {
                k: v
                for k, v in kb_payload.items()
                if k not in ("library_version", "ontology_fingerprint")
            },
        },
    }


def run_kb_branch(
    text: str,
    *,
    metadata: Optional[dict[str, Any]] = None,
    use_corpus: bool = True,
    config_path: Any = None,
    patterns_path: Any = None,
    corpus_path: Any = None,
) -> dict[str, Any]:
    """Run only the knowledge base (heuristics + patterns + optional corpus)."""
    return run_match(
        text,
        model_signals=None,
        metadata=metadata,
        use_corpus=use_corpus,
        config_path=config_path,
        patterns_path=patterns_path,
        corpus_path=corpus_path,
    )


def run_parallel_independent(
    text: str,
    ml_fn: Callable[[str], dict[str, Any]],
    *,
    context: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
    use_corpus: bool = True,
    config_path: Any = None,
    patterns_path: Any = None,
    corpus_path: Any = None,
) -> dict[str, Any]:
    """
    Run ML side and KB side in two threads, then merge.

    `ml_fn` must accept `text` and return a flat dict suitable for the `ml_risk` payload
    (e.g. the same keys as your ScoreResponse model_dump).
    """
    ctx = dict(context or {})
    if "text" not in ctx:
        ctx["text"] = text

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_ml = ex.submit(ml_fn, text)
        f_kb = ex.submit(
            run_kb_branch,
            text,
            metadata=metadata,
            use_corpus=use_corpus,
            config_path=config_path,
            patterns_path=patterns_path,
            corpus_path=corpus_path,
        )
        ml_payload = f_ml.result()
        kb_payload = f_kb.result()

    return merge_ml_and_kb(ml_payload, kb_payload, context=ctx)
