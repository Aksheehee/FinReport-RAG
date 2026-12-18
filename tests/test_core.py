"""Unit tests for the pure logic. They need no PDFs, models, Chroma or Ollama."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from chunk import digit_ratio, pack, split_units          # noqa: E402
from evaluate import first_rank, gold_set                  # noqa: E402
from evaluate_answers import numeric_match                 # noqa: E402
from generate import REFUSAL, claimed_numbers, grounded, parse_numbers      # noqa: E402
from ingest import (clean_text, find_boilerplate, is_spread, page_units,   # noqa: E402
                    parse_filename, strip_boilerplate)
from retrieve import expand_query, rrf                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def test_clean_text_ligatures_hyphens_control_chars():
    t = clean_text("e\ufb00ectively  inter-\nnational\x07 text\n\n\n\nend")
    assert "effectively" in t and "international" in t and "\x07" not in t
    assert "\n\n\n" not in t


def test_hyphen_join_keeps_real_hyphens():
    assert "Terms-and-Conditions" in clean_text("Terms-and-Conditions")


def test_boilerplate_removed_but_content_kept():
    words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
             "november oscar papa quebec romeo sierra tango uniform victor").split()
    pages = [f"Integrated Annual Report 2024-25\nReal content about {words[i]} topic here\n{i}"
             for i in range(len(words))]
    assert find_boilerplate(pages[:5]) == set()                    # tiny docs are never stripped
    boiler = find_boilerplate(pages)
    out = strip_boilerplate(pages[3], boiler)
    assert "Integrated Annual Report" not in out
    assert "Real content" in out and not out.rstrip().endswith("3")


def test_parse_filename():
    assert parse_filename(Path("data/raw/TCS_fy25.pdf")) == ("tcs", "FY25")


def test_spread_split_only_for_listed_files():
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page(width=1188, height=756)
    page.insert_text((50, 100), "LEFT PAGE TEXT")
    page.insert_text((700, 100), "RIGHT PAGE TEXT")
    assert is_spread(page)
    units = page_units(page, True)
    assert [s for s, _ in units] == ["L", "R"]
    assert "LEFT" in units[0][1] and "RIGHT" not in units[0][1]
    assert "RIGHT" in units[1][1] and "LEFT" not in units[1][1]
    assert page_units(page, False)[0][0] == ""           # not in SPREAD_FILES -> untouched
    land = doc.new_page(width=842, height=595)           # normal landscape (ratio 1.41)
    assert not is_spread(land)


def test_digit_ratio_and_table_split():
    assert digit_ratio("1 2 3 4 a") > 0.5
    assert split_units("a 1\nb 2", True) == ["a 1", "b 2"]
    assert len(split_units("One sentence. Another one!", False)) == 2


def test_pack_respects_limit_and_overlap():
    count = lambda s: len(s.split())
    units = [f"sentence number {i} has five" for i in range(20)]   # 5 words each
    chunks = pack(units, max_tokens=12, overlap=5, count=count)
    assert all(count(c) <= 12 for c in chunks)
    assert chunks[0].split("\n")[-1] in chunks[1]                  # overlap carried forward
    flat = " ".join(chunks)
    assert all(u in flat for u in units)                           # nothing lost


def test_rrf_prefers_items_ranked_by_both_lists():
    fused = [k for k, _ in rrf([["a", "b"], ["b", "c"]])]
    assert fused[0] == "b" and set(fused) == {"a", "b", "c"}


def test_expand_query():
    assert "turnover rate" in expand_query("What was the attrition rate")
    assert expand_query("revenue") == "revenue"


def test_parse_numbers_indian_grouping_and_citations():
    assert parse_numbers("Permanent: 3,23,578 [1] and 14.1%") == ["323578", "14.1"]


def test_grounding_ignores_years_and_page_refs():
    ctx = [{"text": "FY 2023-24 turnover 14.1 total 3,23,578"}]
    assert grounded("In FY 2024 the rate was 14.1% (page 214). [1]", ctx)
    assert not grounded("In FY 2024 the rate was 21.9% (page 214). [1]", ctx)
    assert claimed_numbers("hcltech FY25, page 214: 12.99% in FY 2023-24 and fiscal 2025") == ["12.99"]


def test_grounding_check():
    ctx = [{"text": "Total 3,23,578 turnover 14.1 13.6"}]
    assert grounded("It was 14.1%. [1]", ctx)
    assert not grounded("It was 21.9%. [1]", ctx)                  # invented number
    assert grounded(REFUSAL, ctx)


def test_numeric_match_is_exact_not_substring():
    assert numeric_match("Headcount is 3,23,578. [1]", "323578")
    assert numeric_match("Turnover was 14.1%", "14.1")
    assert not numeric_match("It was 114.1%", "14.1")
    assert not numeric_match("21.1%", "14.1")


def test_eval_helpers_and_shipped_gold_set():
    assert gold_set({"gold_pages": "125;138"}) == {125, 138}
    assert first_rank([{"page": 5}, {"page": 125}], {125}) == 2
    assert first_rank([{"page": 5}], {125}) is None
    import csv
    rows = list(csv.DictReader(open(ROOT / "data" / "eval" / "questions.csv", encoding="utf-8")))
    assert len({r["id"] for r in rows}) == len(rows)               # unique ids
    filled = [r for r in rows if r["gold_pages"]]
    assert len(filled) == len(rows) == 39
    for r in filled:
        assert gold_set(r)
        if r["gold_answer"]:
            float(r["gold_answer"])                                # plain number, no commas/%


def test_gold_answers_appear_on_gold_pages_when_data_is_present():
    """Runs only after `python src/ingest.py` (needs data/processed/pages.jsonl)."""
    if not (ROOT / "data" / "processed" / "pages.jsonl").exists():
        pytest.skip("run ingest.py first")
    from verify_gold import main
    assert main() == 0
