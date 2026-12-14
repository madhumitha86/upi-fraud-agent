"""Ask the agent from the terminal.

    python ask.py "Which merchants had a spike this week?"
    python ask.py --explain T0166617       # AI case note for one transaction
"""

import argparse

from dotenv import load_dotenv

from agent import create_agent, load_dataset, make_completer
from agent.explain import build_case, explain_with_llm, template_explanation


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", help="a question in plain English")
    parser.add_argument("--explain", metavar="TXN_ID", help="write a case note for one transaction")
    parser.add_argument("--no-ai", action="store_true", help="with --explain: rule-based note, no API call")
    args = parser.parse_args()
    data = load_dataset()

    if args.explain:
        case = build_case(data, args.explain)
        if case is None:
            raise SystemExit(f"No transaction {args.explain}")
        print(template_explanation(case) if args.no_ai else explain_with_llm(case, make_completer()))
        return
    if not args.question:
        parser.error("give a question or --explain TXN_ID")

    def show(kind, info):
        if kind == "tool_call":
            detail = info["input"].get("purpose") or info["input"].get("query") or info["input"]
            print(f"  -> {info['name']}: {detail}")

    result = create_agent(data).ask(args.question, on_step=show)
    print("\n" + result.answer)


if __name__ == "__main__":
    main()
