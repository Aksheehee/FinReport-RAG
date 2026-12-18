"""Helper for building the gold set: find candidate pages containing given terms."""
import argparse
import json

from config import PAGES_FILE

ap = argparse.ArgumentParser()
ap.add_argument("company")
ap.add_argument("year")
ap.add_argument("terms", nargs="+")
ap.add_argument("--top", type=int, default=8)
a = ap.parse_args()

hits = []
for line in open(PAGES_FILE, encoding="utf-8"):
    p = json.loads(line)
    if p["company"] != a.company or p["year"] != a.year:
        continue
    low = p["text"].lower()
    score = sum(low.count(t.lower()) for t in a.terms)
    if score:
        i = low.find(a.terms[0].lower())
        snip = p["text"][max(0, i - 60): i + 140].replace("\n", " ") if i >= 0 else ""
        hits.append((score, p["page"], p.get("side", ""), snip))
for score, page, side, snip in sorted(hits, reverse=True)[:a.top]:
    print(f"p{page}{side}  score={score}  ...{snip}")
