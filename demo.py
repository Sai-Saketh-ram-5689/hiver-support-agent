"""
demo.py

Minimal CLI demo. Run with a message as an argument, or with no argument
for an interactive prompt.

    python demo.py "My payment was taken but my order was cancelled"
    python demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.agent import run_agent, _load_selected_brand


def print_result(message: str, result: dict):
    print()
    print("Customer message:")
    print(f'  "{message}"')
    print()
    print(f"Intent: {result['intent']}")
    print(f"Confidence: {result['intent_confidence']}")
    print()
    print("Suggested reply:")
    print(f"  {result['reply']}")
    print(f"  (generation mode: {result['generation_mode']})")
    print()
    print(f"Decision: {'ESCALATE' if result['needs_escalation'] else 'AUTO-HANDLE'}")
    if result["needs_escalation"]:
        print(f"Reason: {result['escalation_reason']}")
    print()
    print("Evidence:")
    if result["evidence"]:
        for i, ex in enumerate(result["evidence"], 1):
            print(f"  {i}. [sim={ex['similarity']:.2f}] \"{ex['customer_message']}\" -> \"{ex['historical_response']}\"")
    else:
        print("  (none found)")
    print()


def main():
    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
        result = run_agent(message)
        print_result(message, result)
        return

    print(f"Hiver support agent demo ({_load_selected_brand()}). Type a message, or 'quit' to exit.")
    while True:
        try:
            message = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message or message.lower() in {"quit", "exit"}:
            break
        result = run_agent(message)
        print_result(message, result)


if __name__ == "__main__":
    main()
