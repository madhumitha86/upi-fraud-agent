"""Evaluate the detector (offline) and, with an API key, the agent and its explanations.

    python -m evals.run_eval              # detector precision / recall only, no key needed
    python -m evals.run_eval --agent      # + Q&A accuracy and explanation faithfulness (uses the API)

Results are printed and saved to evals/results/.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from agent import create_agent, get_provider, has_api_key, load_dataset, make_completer, model_name
from agent.explain import build_case, explain_with_llm

HERE = Path(__file__).resolve().parent
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    out = set()
    for m in NUM.findall(text):
        try:
            out.add(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def answer_matches(answer: str, expected) -> bool:
    """True if the expected value appears in the answer (numbers compared loosely, text case-insensitively)."""
    if isinstance(expected, (int, float)):
        got = numbers_in(answer)
        # also accept lakh / crore wording, e.g. "Rs 1.2 lakh"
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(lakh|crore|cr)\b", answer, re.I):
            got.add(float(m.group(1)) * (1e5 if m.group(2).lower() == "lakh" else 1e7))
        return any(abs(g - expected) <= max(0.5, abs(expected) * 0.005) for g in got)
    return str(expected).lower() in answer.lower()


def friendly_error_text(error: str) -> str:
    """Short reason for a failed API call, so a run full of errors isn't mistaken for wrong answers."""
    first = error.strip().splitlines()[0] if error.strip() else "unknown error"
    return first[:200]


def detector_report(data) -> dict:
    m = data.metrics
    print(f"\nDetector, tested on {m['test_transactions']:,} payments ({m['test_period']}), "
          f"{m['test_fraud_transactions']} fraud payments in {m['test_fraud_incidents']} incidents")
    print(f"{'detector':28} {'thresh':>7} {'prec':>6} {'recall':>6} {'f1':>6} {'incident recall':>16}")
    for d in m["detectors"]:
        print(f"{d['detector']:28} {d['threshold']:>7.3f} {d['precision']:>6.1%} {d['recall']:>6.1%} {d['f1']:>6.3f} {d['incident_recall']:>16.0%}")
    print("\nRecall by scenario (combined detector):")
    for s in m["by_scenario"]:
        print(f"  {s['scenario']:18} payments {s['txn_recall']:>5.0%}   incidents {s['incident_recall']:>5.0%}  (n={s['incidents']})")
    return m


def agent_report(data, limit: int | None, n_notes: int) -> dict:
    provider = get_provider()
    questions = [json.loads(line) for line in (HERE / "qa_questions.jsonl").read_text().splitlines() if line.strip()]
    if limit:
        questions = questions[:limit]
    rows = []
    for q in questions:
        expected = data.run_sql(q["sql"]).iloc[0, 0]
        expected = expected.item() if hasattr(expected, "item") else expected
        agent = create_agent(data, provider)  # fresh conversation per question
        t = time.time()
        try:
            result = agent.ask(q["question"])
            answer, error = result.answer, None
        except Exception as exc:
            answer, error = "", str(exc)
        ok = answer_matches(answer, expected)
        rows.append({"id": q["id"], "question": q["question"], "expected": expected, "correct": ok,
                     "seconds": round(time.time() - t, 1), "answer": answer, "error": error})
        status = "PASS" if ok else ("ERROR" if error else "FAIL")
        print(f"  {q['id']}: {status}  expected {expected!r}" + (f"  ({friendly_error_text(error)})" if error else ""))
    accuracy = sum(r["correct"] for r in rows) / len(rows)
    errors = sum(1 for r in rows if r["error"])
    print(f"Q&A accuracy: {accuracy:.0%} ({sum(r['correct'] for r in rows)}/{len(rows)})"
          + (f"  - {errors} question(s) failed with an API error, so this number is not meaningful" if errors else ""))
    if errors == len(rows):
        print("Every call failed. Check that GEMINI_API_KEY is your real key (not the AIza... placeholder in .env) "
              "and that your free quota isn't used up for today: aistudio.google.com/usage")

    # Explanation faithfulness: every number in the AI case note must come from the case file.
    complete = make_completer(provider)
    notes = []
    for txn in data.flagged.sort_values("risk_score", ascending=False)["txn_id"].iloc[::max(1, len(data.flagged) // n_notes)][:n_notes]:
        case = build_case(data, txn)
        try:
            note = explain_with_llm(case, complete)
        except Exception as exc:
            notes.append({"txn_id": txn, "error": str(exc), "faithful": False})
            print(f"  note {txn}: ERROR  ({friendly_error_text(str(exc))})")
            continue
        allowed = numbers_in(json.dumps(case, default=str)) | {round(v, 1) for v in numbers_in(json.dumps(case, default=str))}
        allowed |= set(range(0, 25))  # small counts and hours of day
        unsupported = sorted(n for n in numbers_in(note) if not any(abs(n - a) <= max(0.51, a * 0.01) for a in allowed))
        notes.append({"txn_id": txn, "faithful": not unsupported, "unsupported_numbers": unsupported, "note": note})
    faithful = sum(n["faithful"] for n in notes) / max(len(notes), 1)
    print(f"Explanations with no unsupported numbers: {faithful:.0%} ({sum(n['faithful'] for n in notes)}/{len(notes)})")
    return {"provider": provider, "model": model_name(provider), "qa_accuracy": round(accuracy, 3), "qa": rows,
            "explanation_faithfulness": round(faithful, 3), "explanations": notes}


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", action="store_true", help="also evaluate Q&A and explanations (needs an API key)")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--notes", type=int, default=10, help="how many AI case notes to check")
    args = parser.parse_args()

    data = load_dataset()
    report = {"run_at": datetime.now().isoformat(timespec="seconds"), "detector": detector_report(data)}
    if args.agent:
        if not has_api_key():
            raise SystemExit("Set GEMINI_API_KEY (or LLM_PROVIDER=anthropic + ANTHROPIC_API_KEY) to evaluate the agent.")
        print(f"\nAgent ({model_name()}):")
        report["agent"] = agent_report(data, args.limit, args.notes)
    out = HERE / "results" / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nSaved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
