"""Print the extracted text of one page: python src/show_page.py infosys FY25 135"""
import json
import sys

from config import PAGES_FILE

company, year, page = sys.argv[1], sys.argv[2], int(sys.argv[3])
for line in open(PAGES_FILE, encoding="utf-8"):
    p = json.loads(line)
    if p["company"] == company and p["year"] == year and p["page"] == page:
        print(f"=== {company} {year} page {page}{p.get('side', '')} ===")
        print(p["text"][:6000])
