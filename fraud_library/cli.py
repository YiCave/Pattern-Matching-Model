"""Run from repo root: python -m fraud_library.cli --text '...'"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fraud pattern library — print LLM evidence packet (JSON).")
    p.add_argument("--text", "-t", default="", help="Raw SMS or message text")
    p.add_argument(
        "--file",
        "-f",
        type=Path,
        help="Read message text from file (utf-8)",
    )
    p.add_argument("--config", type=Path, help="Override config YAML")
    p.add_argument("--patterns", type=Path, help="Override patterns.json")
    p.add_argument("--corpus", type=Path, help="Override data/sms_corpus.jsonl")
    p.add_argument("--no-corpus", action="store_true", help="Do not use labeled JSONL neighbors")
    p.add_argument("--no-evidence", action="store_true", help="Omit evidence_atoms in output")
    args = p.parse_args(argv)

    text = args.text
    if args.file:
        text = args.file.read_text(encoding="utf-8").strip()
    if not text:
        p.error("Provide --text or --file")

    from fraud_library.match_pipeline import run_match

    out = run_match(
        text,
        model_signals=None,
        metadata=None,
        config_path=args.config,
        patterns_path=args.patterns,
        corpus_path=args.corpus,
        use_corpus=not args.no_corpus,
        include_evidence=not args.no_evidence,
    )
    json.dump(out, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
