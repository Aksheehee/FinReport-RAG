"""Step 1: PDFs -> cleaned text units (one per PDF page, or per half for spreads)."""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from config import PAGES_FILE, RAW_DIR, SPREAD_FILES


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)               # fixes ligatures like "ﬀ"
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[\x00-\x08\x0b-\x1f]", "", text)         # control characters
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)       # join hyphenated words only
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def find_boilerplate(pages: list[str], min_share: float = 0.25, min_pages: int = 20) -> set[str]:
    """Short lines containing letters that repeat on many pages = headers/footers.
    Documents shorter than `min_pages` units are left untouched (too little evidence)."""
    if len(pages) < min_pages:
        return set()
    counts = Counter()
    for p in pages:
        counts.update({norm_line(l) for l in p.split("\n")
                       if re.search(r"[a-z]", l.lower()) and len(l) < 100})
    return {l for l, c in counts.items() if c >= min_share * max(len(pages), 1)}


def strip_boilerplate(text: str, boiler: set[str]) -> str:
    lines = [l for l in text.split("\n") if norm_line(l) not in boiler]
    while lines and re.fullmatch(r"\d{1,4}", lines[0].strip()):
        lines.pop(0)
    while lines and re.fullmatch(r"\d{1,4}", lines[-1].strip()):
        lines.pop()
    return "\n".join(lines).strip()


def parse_filename(path: Path):
    company, year = path.stem.split("_")          # tcs_FY25.pdf -> ("tcs", "FY25")
    return company.lower(), year.upper()


def is_spread(page) -> bool:
    r = page.rect
    return r.width / r.height > 1.5


def page_units(page, split_ok: bool) -> list[tuple[str, str]]:
    """[(side, raw_text)]. Only files listed in SPREAD_FILES are split into L/R halves."""
    import pymupdf
    if not (split_ok and is_spread(page)):
        return [("", page.get_text("text"))]
    r = page.rect
    mid = r.x0 + r.width / 2
    left = pymupdf.Rect(r.x0, r.y0, mid, r.y1)
    right = pymupdf.Rect(mid, r.y0, r.x1, r.y1)
    return [("L", page.get_text("text", clip=left)),
            ("R", page.get_text("text", clip=right))]


def ingest():
    import pymupdf
    from tqdm import tqdm

    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {RAW_DIR}. Name them like tcs_FY25.pdf (see README).")
    PAGES_FILE.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(PAGES_FILE, "w", encoding="utf-8") as f:
        for pdf_path in pdfs:
            company, year = parse_filename(pdf_path)
            doc = pymupdf.open(pdf_path)
            units = []
            for page_no, page in enumerate(tqdm(doc, desc=pdf_path.name), start=1):
                for side, raw in page_units(page, pdf_path.name in SPREAD_FILES):
                    units.append((page_no, side, clean_text(raw)))
            boiler = find_boilerplate([u[2] for u in units])
            kept = 0
            for page_no, side, text in units:
                text = strip_boilerplate(text, boiler)
                if len(text) < 50:
                    continue
                f.write(json.dumps({"company": company, "year": year, "page": page_no,
                                    "side": side, "source": pdf_path.name, "text": text},
                                   ensure_ascii=False) + "\n")
                kept += 1
            total += kept
            print(f"  {pdf_path.name}: {kept} text units, {len(boiler)} header/footer patterns removed")
    print(f"Saved {total} text units to {PAGES_FILE}")


if __name__ == "__main__":
    ingest()
