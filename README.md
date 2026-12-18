# FinReport RAG: Annual Report Q&A with Page Citations

A Retrieval-Augmented Generation system over **10 annual reports (FY24, FY25)** of **TCS, Infosys, Wipro, HCLTech and Tech Mahindra** (4,385 text units, 14,834 chunks, 14,646 embedded). It answers questions with **PDF page citations**, runs **fully locally** (Ollama), and is **measured** on a hand-verified gold set instead of being judged by eye.

> FY25 = April 2024 to March 2025. Cited pages are PDF page numbers (TCS FY25 is a two-page-spread PDF, so its pages carry an L/R half).

**A correct answer, traceable to its source page (Tech Mahindra FY24 turnover = 10.0%, PDF page 249):**

![Correct answer](docs/answer.png)

**An honest refusal (HCLTech FY24: that PDF's turnover table has garbled text, so the system says it cannot find the answer instead of guessing):**

![Honest refusal](docs/refusal.png)

## Pipeline

```
PDFs -> ingest (clean, strip headers/footers, split spreads) -> chunk (256 tokens, sentence-aware)
     -> embed (BGE-small) -> ChromaDB (company/year metadata)
question -> retrieve (vector | hybrid BM25+vector with RRF | + query expansion | + reranker)
         -> top-k passages -> Qwen2.5-3B via Ollama -> answer + [n] citations
         -> grounding check (flags numbers asserted by the answer that are not in the retrieved text)
```

## Data problems found and fixed

| Problem | How it was found | Fix |
|---|---|---|
| Fiscal-year labels off by one (files labelled FY24 were 2024-25) | Counted "20XX-YY" patterns inside each PDF | Renamed files; labels are now verified from the text |
| `tcs_FY25.pdf` is two-page spreads (169 PDF pages, about 337 printed) | Page width/height ratio of 1.57 | Split each spread into L/R halves (only for files in `SPREAD_FILES`) |
| Infosys/Wipro landscape pages are single pages, not spreads | A first, looser rule split tables in half | Spread threshold raised to 1.5 plus an explicit file list |
| Repeated headers/footers, control characters, ligatures | Reading sample pages | Frequency-based boilerplate removal, NFKC normalisation |
| `hcltech_FY24.pdf`: about 8% of pages extract as garbled text (font encoding) | Heuristic scan; e.g. the turnover table on p183 has no readable values | Not fixed (would need OCR); HCLTech FY24 excluded from the gold set |
| Tables extract as flat number lists | Reading sample pages | Table chunks flagged (`is_table`); handled in the prompt; see error analysis |

## Evaluation

**Gold set:** `data/eval/questions.csv`, 39 questions (31 on FY25 across all five companies, 8 on FY24 for four companies). Each asks for a BRSR or financial fact (permanent headcount, turnover rate, total energy, Scope 1 emissions, consolidated revenue) or a text topic (cybersecurity risks), and lists the PDF page(s) holding the answer. Every gold number was checked by hand and is re-checked by `python src/verify_gold.py` (all 39 pass).

### Retrieval (Hit@k and MRR on the gold page, 256-token chunks)

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|
| Vector (BGE-small) | 49% | 67% | 79% | 90% | 0.617 |
| Hybrid (BM25 + vector, RRF) | 38% | 69% | 79% | 85% | 0.561 |
| Hybrid + query expansion | 38% | 69% | 79% | 85% | 0.561 |

Hybrid vs vector, question by question: better on 9, worse on 9, identical on 21.

### End-to-end answers (Qwen2.5-3B, hybrid retrieval, 3 passages, exact numeric match on 34 numeric questions)

**Answer accuracy: 19/34 = 56%.** Six answers were refusals ("I could not find this").

Error analysis of the 15 wrong answers:

| Cause | Count | Example |
|---|---|---|
| Gold page was among the 3 passages, model returned a wrong number | 7 | Infosys FY25 turnover read as 21.1% (the FY2023 male cell) instead of 14.1% |
| Gold page was among the 3 passages, model refused anyway | 3 | Wipro FY24 turnover (page ranked 1st) |
| Gold page was not among the 3 passages | 5 | Wipro and Tech Mahindra revenue (not in top 10); Infosys renewable energy (ranked 4th, only 3 passages passed) |

So about two thirds of the failures (10 of 15) are generation errors on tables, not retrieval errors. "Page in top 3" is a page-level check; the exact chunk holding the number may still be missing.

## Findings

- **Hybrid search did not beat plain vector retrieval.** Top-1 and MRR were lower, Hit@5 was tied, and Hit@10 was lower. It helped several FY24 headcount/turnover questions and hurt revenue and cybersecurity questions (hypothesis: BM25 favours pages that repeat the query words, not the table holding the answer; not verified).
- **An early result did not hold up.** On the first 13 questions hybrid looked better (Hit@5 92% vs 85%) and a bge-reranker-base cross-encoder looked worse (MRR 0.66 to 0.46). With 39 questions the hybrid gain disappeared, so I treat the 13-question numbers as small-sample noise. The reranker was not re-run on 39 questions.
-- **The "attrition" wording hurts vector search, and query expansion recovers most of it (small probe, 5 questions).** Asking the five verified turnover facts as "attrition rate" instead of "turnover rate" pushed the right page from rank 2 to 9 for Infosys, from 1 to 3 for TCS, and out of the top 10 for Tech Mahindra under vector search (Hit@5 60%, MRR 0.389). Hybrid search reached Hit@5 100% (MRR 0.457), and hybrid with the rewrite rule reached MRR 0.550. Caveat: the rule was written after seeing this gap and n=5, so this demonstrates the problem rather than proving the fix generalises. On the 39-question benchmark the rule never fires, which is why `hybrid_expand` equals `hybrid` there.
- **Vocabulary mismatch is real.** BRSR tables say "turnover rate" while users say "attrition"; Wipro labels revenue "Revenues", so its revenue page ranks 322nd under plain keyword search.
- **The grounding check cannot catch the main failure.** Wrong-cell answers use real numbers from the retrieved text. It flagged three answers in the run, two of which were correct (it counted a year and a page number as claims); it now ignores years, page references and dates.
- **A 3B model struggles to read flattened tables**, choosing the wrong year column. A larger model (`FINRAG_LLM=qwen2.5:7b`) or structured table extraction are the obvious next steps; neither has been measured.

## Limitations

- 39 questions is small; one question moves a metric by about 2.5 to 3 points, so differences of one or two rows are noise.
- Turnover definitions differ by company (several report voluntary IT-services attrition), so cross-company comparisons are not like for like.
- Units differ (energy in GJ or MJ; revenue in crore or million), so gold answers are raw numbers in each report's own unit.
- Some PDFs lose letters in extraction ("par of"); embeddings tolerate it, but it affects keyword search.
- Chart pages extract as unlabeled numbers; HCLTech FY24 has garbled pages (see above).

## Setup (Windows PowerShell; on macOS/Linux use `source venv/bin/activate`)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com), then `ollama pull qwen2.5:3b`. Use another model with `FINRAG_LLM=qwen2.5:7b`.

Put the PDFs in `data/raw/` named `company_FY24.pdf` / `company_FY25.pdf`, with companies `infosys`, `tcs`, `wipro`, `hcltech`, `tm` (download from each company's Investor Relations page; **check the year inside the PDF**, 2024-25 = FY25). If a PDF turns out to be a two-page-spread file, add its name to `SPREAD_FILES` in `src/config.py`.

## Run

```powershell
python src\ingest.py                       # PDFs -> data/processed/pages.jsonl (4,385 units)
python src\verify_gold.py                  # confirm every gold answer is on its gold page
python src\chunk.py --size 256 --overlap 40
python src\embed.py --size 256             # CPU: about 30-45 minutes for all 10 reports
python src\retrieve.py "total turnover rate permanent employees" --company tcs --year FY25
python src\generate.py "What was the total turnover rate for permanent employees" --company infosys --year FY25
python src\evaluate.py                     # vector vs hybrid vs hybrid_expand on the 39-question set
python src\evaluate.py --csv data\eval\questions_vocab_gap.csv   # "attrition" wording probe
python src\evaluate_answers.py --mode vector --k 5               # end-to-end accuracy, other settings
streamlit run app\app.py
pytest -q                                  # unit tests
```

Quick test of the whole chain in about a minute: `python src\embed.py --size 256 --only infosys_FY25`.

## Extending the gold set

`python src\find_pages.py wipro FY25 "turnover rate" permanent` lists candidate pages; `python src\show_page.py wipro FY25 468` prints a page. Verify in the PDF, then fill `gold_pages` (semicolon-separated PDF pages) and `gold_answer` (plain number, no commas or %) in `data/eval/questions.csv`. Empty rows are skipped.

## Project layout

```
src/   config.py ingest.py chunk.py embed.py retrieve.py generate.py
       evaluate.py evaluate_answers.py verify_gold.py find_pages.py show_page.py
app/   app.py (Streamlit)    tests/ test_core.py    data/eval/ questions.csv questions_vocab_gap.csv
```
