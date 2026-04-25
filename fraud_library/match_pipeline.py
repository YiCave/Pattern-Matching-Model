"""
End-to-end: text + optional model signals + metadata → evidence + LLM packet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fraud_library.config import load_config
from fraud_library.explanation.packet_builder import build_packet, merge_cohort_boost
from fraud_library.governance import versioning
from fraud_library.ingest.normalize_evidence import normalize_evidence
from fraud_library.ingest.sms_corpus import DEFAULT_CORPUS, LabeledSMSCorpus
from fraud_library.matching.contradiction import apply_contradiction
from fraud_library.matching.retriever import retrieve_candidates
from fraud_library.matching.scorer import score_pattern
from fraud_library.ontology.loaders import get_active_patterns, load_pattern_library

# Project root (parent of `fraud_library/`), e.g. TNGD/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _pick_corpus_file(config: dict[str, Any], override: Path | None) -> Path | None:
    """Override path, then config.corpus.path, then built-in default. Honors corpus.enabled for auto paths only."""
    ccfg = (config or {}).get("corpus") or {}
    if override is not None:
        p = override if override.is_file() else (PROJECT_ROOT / override)
        if p.is_file():
            return p.resolve()
    if not ccfg.get("enabled", True):
        return None
    raw = str(ccfg.get("path", "data/sms_corpus.jsonl") or "data/sms_corpus.jsonl")
    for candidate in (PROJECT_ROOT / raw, Path(raw).expanduser(), DEFAULT_CORPUS):
        if candidate.is_file():
            return candidate.resolve()
    return None


def run_match(
    raw_text: str,
    model_signals: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    *,
    config_path: Path | None = None,
    patterns_path: Path | None = None,
    corpus_path: Path | None = None,
    include_evidence: bool = True,
    include_draft_patterns: bool = False,
    use_corpus: bool = True,
) -> dict[str, Any]:
    """
    Run the fraud pattern library pipeline.

    When ``knowledge_base/data/sms_corpus.jsonl`` exists (from ``python knowledge_base/scripts/build_sms_corpus.py``),
    retrieves labeled near-neighbors for independent verification (see ``dataset_anchors``).

    Returns a dict with ``library_version``, ``config_id``, ``evidence_atoms`` (optional),
    ``dataset_anchors`` (when corpus is available), and the LLM packet fields.
    """
    if config_path is not None and not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = load_config(config_path)

    lib = load_pattern_library(patterns_path)
    patterns = get_active_patterns(lib, include_draft=include_draft_patterns)
    by_id = {p["pattern_id"]: p for p in lib.get("patterns", [])}

    atoms = normalize_evidence(raw_text or "", model_signals, metadata)
    candidates = retrieve_candidates(raw_text or "", atoms, patterns, config)

    scored: list = []
    for p in candidates:
        scored.append(score_pattern(p, atoms, config))
    after = apply_contradiction(scored, config)

    ccfg = (config or {}).get("corpus", {})
    neighbors: list[dict[str, Any]] = []
    dataset_summary: dict[str, Any] = {}
    cohort_boost = 0.0
    corpus_note: str | None = None
    corpus_file: Path | None = _pick_corpus_file(config, corpus_path) if use_corpus else None
    if use_corpus and corpus_file is not None:
        corp = LabeledSMSCorpus(corpus_file)
        if corp.is_available():
            k = int(ccfg.get("k_neighbors", 5))
            ms = float(ccfg.get("min_similarity", 0.1))
            neighbors = corp.neighbors(raw_text or "", k=k, min_similarity=ms)
            dataset_summary = {**LabeledSMSCorpus.summarize(neighbors), "corpus_path": str(corpus_file)}
            cohort_boost, cohort_note = merge_cohort_boost(dataset_summary, ccfg)
            if cohort_note:
                corpus_note = cohort_note
        else:
            corpus_note = corp.error or "empty or unreadable corpus"
    elif use_corpus and ccfg.get("enabled", True):
        corpus_note = (
            f"Build labeled corpus first: python knowledge_base/scripts/build_sms_corpus.py "
            f"(expected e.g. {PROJECT_ROOT / 'data' / 'sms_corpus.jsonl'})"
        )

    packet = build_packet(after, by_id, config, cohort_score_boost=cohort_boost, cohort_note=corpus_note)

    out: dict[str, Any] = {
        "library_version": lib.get("library_version", "unknown"),
        "ontology_fingerprint": versioning.ontology_fingerprint(patterns_path),
        "config_id": config.get("library_id", "fraud_pattern_lib"),
        "matched_patterns": packet["matched_patterns"],
        "overall_pattern_risk": packet["overall_pattern_risk"],
        "top_contradictions": packet["top_contradictions"],
        "decision_hint": packet["decision_hint"],
        "summary_reason": packet["summary_reason"],
    }
    if include_evidence:
        out["evidence_atoms"] = [a.to_dict() for a in atoms]
    if use_corpus and ccfg.get("enabled", True):
        if neighbors:
            out["dataset_anchors"] = {
                "neighbors": neighbors,
                "summary": dataset_summary,
            }
        else:
            out["dataset_anchors"] = {
                "neighbors": [],
                "summary": {
                    **dataset_summary,
                    "note": corpus_note
                    or "no similar labeled rows above min_similarity (or run: knowledge_base/scripts/build_sms_corpus.py)",
                },
            }
    return out
