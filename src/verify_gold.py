"""Check that every gold answer in questions.csv really appears on its gold page(s) in the extracted text.
Run after ingest.py:  python src/verify_gold.py   (exit code 1 if any row fails)"""
import csv
import json
import re
import sys

from config import PAGES_FILE, QUESTIONS_CSV


def numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))]


def main() -> int:
    pages = {}
    for line in open(PAGES_FILE, encoding="utf-8"):
        p = json.loads(line)
        pages.setdefault((p["company"], p["year"], p["page"]), []).append(p["text"])
    bad = checked = 0
    for r in csv.DictReader(open(QUESTIONS_CSV, encoding="utf-8")):
        if not r["gold_pages"].strip():
            continue
        text = " ".join(t for pg in r["gold_pages"].split(";")
                        for t in pages.get((r["company"], r["year"], int(pg)), []))
        if r["gold_answer"].strip():
            ok = float(r["gold_answer"]) in numbers(text)
        else:
            ok = "cyber" in text.lower()
        checked += 1
        if not ok:
            bad += 1
            print(f'FAIL #{r["id"]} {r["company"]} {r["year"]} pages={r["gold_pages"]} gold={r["gold_answer"]}')
    print(f"checked {checked} gold rows, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
