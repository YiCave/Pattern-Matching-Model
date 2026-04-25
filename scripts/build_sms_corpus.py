"""
Build a single JSONL corpus from the project's labeled sources.

Reads (by default, under ``knowledge_base/datasets/``):
  - Combined-Labeled-Dataset (1).csv  → columns: message, spam label, smishing label
  - SMSSmishCollection.txt            → tab-separated: ham|smish  + message

Run from TNGD repo root:
  python knowledge_base/scripts/build_sms_corpus.py
  python knowledge_base/scripts/build_sms_corpus.py --out knowledge_base/data/sms_corpus.jsonl

Output: one JSON object per line:
  { "id", "text", "source", "spam" (0|1), "smishing" (0|1) }
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_DATA = REPO / "datasets"
DEFAULT_CSV = _DATA / "Combined-Labeled-Dataset (1).csv"
DEFAULT_TXT = _DATA / "SMSSmishCollection.txt"
DEFAULT_OUT = REPO / "data" / "sms_corpus.jsonl"


def _msg_id(text: str, source: str, seq: int) -> str:
    h = hashlib.sha256(f"{source}:{text[:500]}".encode("utf-8", errors="replace")).hexdigest()[:10]
    return f"{source[:2]}:{seq}:{h}"


def _parse_spam_int(x: str) -> int | None:
    s = str(x).strip()
    if s == "" or s.lower() in ("nan", "none"):
        return None
    if s.lower() == "smishing":
        return 1
    try:
        return 1 if int(float(s)) != 0 else 0
    except ValueError:
        return None


def _parse_smish_int(x: str) -> int | None:
    s = str(x).strip()
    if s == "" or s.lower() in ("nan",):
        return None
    try:
        return 1 if int(float(s)) != 0 else 0
    except ValueError:
        return None


def iter_combined(path: Path) -> object:
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            m = (row.get("message") or row.get("Message") or "").strip()
            if not m or len(m) < 2:
                continue
            spam_raw = _parse_spam_int(str(row.get("spam label", "")))
            smish_raw = _parse_smish_int(str(row.get("smishing label", "")))
            if smish_raw is not None and spam_raw is None:
                spam = 1 if smish_raw else 0
            else:
                spam = spam_raw if spam_raw is not None else 0
            smishing = smish_raw if smish_raw is not None else 0
            if str(row.get("spam label", "")).strip().lower() == "smishing":
                smishing = 1
                spam = max(int(spam), 1)
            yield {
                "text": m,
                "source": "combined_labeled",
                "spam": int(spam),
                "smishing": int(smishing),
            }


def iter_smish_file(path: Path) -> None:
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n\r")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            label, text = parts[0].strip().lower(), parts[1].strip()
            if not text or len(text) < 2:
                continue
            is_smish = 1 if label in ("smish", "smishing", "spam", "1") else 0
            yield {
                "text": text,
                "source": "uk_smssmish_collection",
                "spam": 1 if is_smish else 0,
                "smishing": 1 if is_smish else 0,
            }


def build(
    out_path: Path,
    csv_path: Path | None = None,
    txt_path: Path | None = None,
) -> dict[str, int | str]:
    csv_path = csv_path or DEFAULT_CSV
    txt_path = txt_path or DEFAULT_TXT
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    wrote = 0
    counter: Counter = Counter()
    with out_path.open("w", encoding="utf-8") as w:
        if csv_path.is_file():
            for i, rec in enumerate(iter_combined(csv_path)):
                t = re.sub(r"\s+", " ", rec["text"].strip())[:2000]
                key = t.lower()[:2000]
                if key in seen:
                    counter["deduped"] += 1
                    continue
                seen.add(key)
                obj = {**rec, "text": t, "id": _msg_id(t, "c", i)}
                w.write(json.dumps(obj, ensure_ascii=False) + "\n")
                wrote += 1
        else:
            counter["missing_csv"] = 1

        if txt_path.is_file():
            for i, rec in enumerate(iter_smish_file(txt_path)):
                t = re.sub(r"\s+", " ", rec["text"].strip())[:2000]
                key = t.lower()[:2000]
                if key in seen:
                    counter["deduped"] += 1
                    continue
                seen.add(key)
                obj = {**rec, "text": t, "id": _msg_id(t, "s", i)}
                w.write(json.dumps(obj, ensure_ascii=False) + "\n")
                wrote += 1
        else:
            counter["missing_txt"] = 1

    meta = {
        "output_path": str(out_path),
        "lines_written": wrote,
        "deduped": int(counter.get("deduped", 0)),
        "sources": {
            "combined_csv": str(csv_path) if csv_path.is_file() else "missing",
            "uk_txt": str(txt_path) if txt_path.is_file() else "missing",
        },
    }
    sidecar = out_path.with_suffix(out_path.suffix + ".meta.json")
    sidecar.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSONL")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--txt", type=Path, default=DEFAULT_TXT)
    args = ap.parse_args()
    meta = build(args.out, args.csv, args.txt)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
