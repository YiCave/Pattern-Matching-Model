#!/usr/bin/env python3
"""
Interactive local test for merged knowledge base + ML model output (KnowledgeBase version).

Run from the knowledge_base directory:
    cd knowledge_base
    python local_test_interactive.py

This script manually types test cases to see the merged JSON output
from both the pattern matching knowledge base and the BERT ML stack.
"""

import sys
import json
from pathlib import Path
from typing import Any, Optional

# Setup path - this file should be in knowledge_base/ root
REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_PATH = REPO_ROOT / "backend"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_PATH) not in sys.path:
    sys.path.insert(0, str(BACKEND_PATH))

# Now import after paths are set
try:
    from backend.services.llm_context_service import run_merged_llm_context
except ImportError as e:
    print(f"ERROR: Could not import llm_context_service: {e}")
    print(f"Make sure you're running from the TNGD root directory or knowledge_base is properly set up.")
    sys.exit(1)


def format_json_output(data: dict[str, Any]) -> str:
    """Pretty-print the merged output with focus on key fields."""
    # Create a summary view with key sections
    output = {
        "metadata": data.get("meta", {}),
        "ml_risk_summary": {
            "risk_level": data.get("ml_risk", {}).get("payload", {}).get("risk_level"),
            "risk_score": data.get("ml_risk", {}).get("payload", {}).get("risk_score"),
            "top_categories": data.get("ml_risk", {}).get("payload", {}).get("top_categories"),
        },
        "pattern_matching_summary": {
            "matched_patterns": data.get("pattern_knowledge", {}).get("payload", {}).get("matched_patterns", []),
            "config_id": data.get("pattern_knowledge", {}).get("payload", {}).get("config_id"),
        },
        "full_response": data,
    }
    return json.dumps(output, indent=2, default=str)


def get_optional_float(prompt: str) -> Optional[float]:
    """Get optional float input from user."""
    try:
        value = input(prompt).strip()
        if not value:
            return None
        return float(value)
    except ValueError:
        print("Invalid number, skipping...")
        return None


def get_optional_string(prompt: str, default: str = "") -> str:
    """Get optional string input from user."""
    value = input(prompt).strip()
    return value if value else default


def run_test(
    text: str,
    amount: Optional[float] = None,
    currency: str = "MYR",
    transaction_id: Optional[str] = None,
    sender_id: Optional[str] = None,
    receiver_id: Optional[str] = None,
) -> dict[str, Any]:
    """Run the merged LLM context and return results."""
    print("\n⏳ Processing (running both pattern matching and ML models in parallel)...\n")
    
    try:
        result = run_merged_llm_context(
            text=text,
            amount=amount,
            currency=currency,
            transaction_id=transaction_id,
            sender_id=sender_id,
            receiver_id=receiver_id,
            metadata=None,
            use_corpus=True,
        )
        return result
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


def main():
    """Main interactive loop."""
    print("=" * 80)
    print("🔍 MERGED FRAUD DETECTION TEST (Knowledge Base + ML Models)")
    print("=" * 80)
    print("\nThis tool runs both in parallel:")
    print("  1. Pattern Matching Knowledge Base")
    print("     - Heuristics + fraud patterns")
    print("     - SMS corpus similarity matching")
    print("     - Dataset anchors")
    print()
    print("  2. ML Models Stack")
    print("     - BERT text classification")
    print("     - Semantic similarity")
    print("     - Risk scoring (phishing, smishing, etc.)")
    print()
    print("Results are merged and returned as a single JSON response.\n")
    
    while True:
        try:
            # Get main input
            text = input("Enter text (or 'exit' to quit): ").strip()
            if text.lower() in ("exit", "quit", "q"):
                print("\n👋 Goodbye!")
                break
            
            if not text:
                print("❌ Text cannot be empty.")
                continue
            
            # Get optional fields
            amount = get_optional_float("Amount (optional, press Enter to skip): ")
            currency = get_optional_string("Currency (default: MYR): ", "MYR")
            transaction_id = get_optional_string("Transaction ID (optional): ")
            sender_id = get_optional_string("Sender ID (optional): ")
            receiver_id = get_optional_string("Receiver ID (optional): ")
            
            # Run test
            result = run_test(
                text=text,
                amount=amount,
                currency=currency,
                transaction_id=transaction_id or None,
                sender_id=sender_id or None,
                receiver_id=receiver_id or None,
            )
            
            # Display result
            print("\n" + "=" * 80)
            print("✅ MERGED OUTPUT:")
            print("=" * 80)
            print(format_json_output(result))
            print("=" * 80 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
