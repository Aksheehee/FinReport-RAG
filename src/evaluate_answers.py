"""End-to-end answer accuracy on numeric gold answers (exact numeric match) + grounding rate."""
import argparse
import csv

from config import EVAL_DIR, QUESTIONS_CSV
from generate import REFUSAL, answer, parse_numbers


def numeric_match(answer_text: str, gold: str) -> bool:
    try:
        g = float(gold.replace(",", ""))
    except ValueError:
        return False
    return any(abs(float(n) - g) < 1e-9 for n in parse_numbers(answer_text))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--model", default=None, help="override LLM, e.g. qwen2.5:7b")
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(open(QUESTIONS_CSV, encoding="utf-8"))
            if (r.get("gold_answer") or "").strip()]
    correct = refused = ungrounded = 0
    out = []
    for r in rows:
        res = answer(r["question"], r["company"], r["year"], k=a.k, mode=a.mode, model=a.model)
        ok = numeric_match(res["answer"], r["gold_answer"])
        correct += ok
        refused += res["answer"].strip().startswith(REFUSAL)
        ungrounded += not res["grounded"]
        out.append({"id": r["id"], "company": r["company"], "gold": r["gold_answer"],
                    "correct": ok, "grounded": res["grounded"], "answer": res["answer"]})
        print(f'#{r["id"]:>3} {r["company"]:8} gold={r["gold_answer"]:>8} correct={ok} '
              f'grounded={res["grounded"]}\n      {res["answer"][:140]!r}')

    n = len(rows)
    print(f"\nAnswer accuracy: {correct}/{n} = {correct / n:.0%}  | refusals: {refused}  "
          f"| ungrounded answers: {ungrounded}")
    with open(EVAL_DIR / "answers_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
