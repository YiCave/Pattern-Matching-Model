#!/usr/bin/env python3
"""Interactive fraud detection tester - type messages and see results."""

import json
from fraud_library.match_pipeline import run_match

def print_result(result):
    """Pretty print the analysis result."""
    print("\n" + "="*70)
    print("ANALYSIS RESULT")
    print("="*70)
    print(f"Overall Risk: {result.get('overall_pattern_risk', 'N/A')}")
    print(f"Decision: {result.get('decision_hint', 'N/A')}")
    print(f"Summary: {result.get('summary_reason', 'N/A')}")
    
    print("\nMatched Patterns:")
    patterns = result.get('matched_patterns', [])
    if patterns:
        for p in patterns:
            print(f"  - {p['pattern_name']} (score: {p['match_score']:.2f})")
    else:
        print("  (none detected)")
    
    print("\nEvidence Atoms:")
    atoms = result.get('evidence_atoms', [])
    if atoms:
        for a in atoms:
            print(f"  - {a['evidence_type']} (conf: {a['confidence']:.2f})")
    else:
        print("  (none detected)")
    
    print("\n" + "="*70 + "\n")

def main():
    print("\n" + "="*70)
    print("FRAUD DETECTION INTERACTIVE TESTER")
    print("="*70)
    print("Type a message to analyze, or 'quit' to exit")
    print("="*70 + "\n")
    
    while True:
        try:
            text = input("Enter SMS text: ").strip()
            
            if text.lower() in ('quit', 'exit', 'q'):
                print("Goodbye!")
                break
            
            if not text:
                print("Please enter some text.\n")
                continue
            
            result = run_match(text, include_evidence=True, use_corpus=True)
            print_result(result)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}\n")

if __name__ == "__main__":
    main()
