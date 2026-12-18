"""Retrieval evaluation: Hit@k and MRR on the gold set, for several retrieval modes."""
import argparse
import csv
from pathlib import Path

from config import EVAL_DIR, QUESTIONS_CSV
from retrieve import MODES, search

KS = (1, 3, 5, 10)


def load_rows(path=QUESTIONS_CSV):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return rows, [r for r in rows if (r.get("gold_pages") or "").strip()]


def gold_set(row) -> set[int]:
    return {int(p.strip()) for p in row["gold_pages"].split(";") if p.strip()}


def first_rank(results, gold):
    for i, c in enumerate(results, 1):
        if c["page"] in gold:
            return i
    return None


def run(mode, rows, size):
    hits = {k: 0 for k in KS}
    rr = 0.0
    ranks = {}
    for r in rows:
        res = search(r["question"], mode=mode, size=size, k=max(KS),
                     company=r["company"], year=r["year"])
        first = first_rank(res, gold_set(r))
        ranks[r["id"]] = first
        for k in KS:
            hits[k] += bool(first and first <= k)
        rr += 1 / first if first else 0
    n = len(rows)
    return {"hits": {k: hits[k] / n for k in KS}, "mrr": rr / n, "ranks": ranks}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="vector,hybrid,hybrid_expand",
                    help=f"comma list from {list(MODES)} (rerank is slow on CPU)")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--csv", default=str(QUESTIONS_CSV), help="question file (default: the 39-question benchmark)")
    a = ap.parse_args()

    csv_path = Path(a.csv)
    all_rows, rows = load_rows(csv_path)
    print(f"CSV rows: {len(all_rows)}, with gold_pages filled: {len(rows)}")
    modes = [m.strip() for m in a.modes.split(",")]
    results = {m: run(m, rows, a.size) for m in modes}

    print("\nFirst correct rank per question (None = not in top 10):")
    print("id   company   " + "  ".join(f"{m:>13}" for m in modes))
    for r in rows:
        print(f'{r["id"]:>3}  {r["company"]:8}  ' +
              "  ".join(f'{str(results[m]["ranks"][r["id"]]):>13}' for m in modes))

    lines = ["| Method | " + " | ".join(f"Hit@{k}" for k in KS) + " | MRR |",
             "|---|" + "---|" * (len(KS) + 1)]
    for m in modes:
        s = results[m]
        lines.append(f"| {m} | " + " | ".join(f'{s["hits"][k]:.0%}' for k in KS) + f" | {s['mrr']:.3f} |")
    table = "\n".join(lines)
    print(f"\n{len(rows)} questions\n" + table)
    out = "results.md" if csv_path == QUESTIONS_CSV else f"results_{csv_path.stem}.md"
    (EVAL_DIR / out).write_text(f"{len(rows)} questions\n\n{table}\n", encoding="utf-8")
