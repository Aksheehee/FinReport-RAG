"""Central configuration. Every other script imports paths and model names from here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "data" / "eval"
CHROMA_DIR = ROOT / "data" / "chroma"
PAGES_FILE = PROC_DIR / "pages.jsonl"
QUESTIONS_CSV = EVAL_DIR / "questions.csv"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LLM_MODEL = os.getenv("FINRAG_LLM", "qwen2.5:3b")   # e.g. set FINRAG_LLM=qwen2.5:7b

# PDFs that are confirmed two-page spreads (one PDF page = two printed pages).
SPREAD_FILES = {"tcs_FY25.pdf"}

COMPANIES = ["infosys", "tcs", "wipro", "hcltech", "tm"]
YEARS = ["FY24", "FY25"]   # FY25 = April 2024 - March 2025
