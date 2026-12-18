"""Step 5: grounded answer generation with a local LLM (Ollama) + a numeric grounding check."""
import argparse
import re

from config import LLM_MODEL
from retrieve import search

REFUSAL = "I could not find this in the retrieved documents."

SYSTEM = (
    "You answer questions about company annual reports using ONLY the numbered "
    "context passages provided. Rules:\n"
    f"1. If no passage directly answers the exact question (same metric, company, year), "
    f"reply exactly: \"{REFUSAL}\"\n"
    "2. In tables, values are listed row by row after the column headers. Columns usually repeat "
    "per year in the order shown in the headers. For a given year, use ONLY the columns under that year. "
    "The most recent year (e.g. FY 2025) is normally listed FIRST. 'Total' columns beat Male/Female columns "
    "unless the question asks for a gender.\n"
    "3. Answer in 1-3 sentences with a citation like [1] after every sentence.\n"
    "4. Copy numbers exactly as written, with units. Do not infer or calculate."
)


def build_prompt(question, chunks):
    ctx = "\n\n".join(
        f"[{i}] ({c['company']} {c['year']}, page {c['page']}{c['side']})\n{c['text']}"
        for i, c in enumerate(chunks, 1))
    return f"Context passages:\n\n{ctx}\n\nQuestion: {question}\n\nAnswer:"


def parse_numbers(text: str) -> list[str]:
    """Numbers in text, commas removed (3,23,578 -> 323578). Citations like [1] are ignored."""
    text = re.sub(r"\[\d+\]", " ", text)
    out = []
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        out.append(m.replace(",", ""))
    return out


def claimed_numbers(answer: str) -> list[str]:
    """Numbers the answer asserts. Ignores citation markers, page references ("page 214"),
    fiscal-year labels ("FY25", "fiscal 2025", "2023-24") and calendar years, which are not
    facts taken from a table cell."""
    text = re.sub(r"(?i)\bpages?\s*\d+(?:\s*[-,]\s*\d+)*", " ", answer)
    text = re.sub(r"(?i)\b(?:FY|fiscal(?: year)?)\s*\d{2,4}(?:\s*[-–/]\s*\d{2,4})?", " ", text)
    text = re.sub(r"\b(?:19|20)\d\d\s*[-–/]\s*\d{2,4}\b", " ", text)
    text = re.sub(r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+(?:19|20)\d\d", " ", text)
    return [n for n in parse_numbers(text)
            if not re.fullmatch(r"(?:19|20)\d\d", n) and not re.fullmatch(r"\d", n)]


def grounded(answer: str, chunks: list[dict]) -> bool:
    """True if every number the answer asserts appears in the retrieved text.
    Catches invented figures; it cannot catch a real number read from the wrong table cell."""
    if answer.strip().startswith(REFUSAL):
        return True
    ctx = " ".join(c["text"] for c in chunks).replace(",", "")
    return all(n in ctx for n in claimed_numbers(answer))


def answer(question, company=None, year=None, k=3, mode="hybrid", model=None):
    chunks = search(question, mode=mode, k=k, company=company, year=year)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_prompt(question, chunks)}]
    try:
        import ollama
        resp = ollama.chat(model=model or LLM_MODEL, messages=messages,
                           options={"temperature": 0, "num_ctx": 4096})
        text = resp["message"]["content"]
    except Exception as e:                      # Ollama not running / model missing
        text = (f"[LLM unavailable: {e}] Start Ollama and run `ollama pull {model or LLM_MODEL}`. "
                "Retrieved passages are still shown below.")
    return {"answer": text, "sources": chunks, "grounded": grounded(text, chunks)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--company")
    ap.add_argument("--year")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--mode", default="hybrid")
    a = ap.parse_args()
    res = answer(" ".join(a.question), a.company, a.year, a.k, a.mode)
    print("\nANSWER:\n" + res["answer"])
    if not res["grounded"]:
        print("\nWARNING: the answer contains numbers not found in the retrieved passages.")
    print("\nSOURCES:")
    for i, c in enumerate(res["sources"], 1):
        print(f"[{i}] {c['source']} page {c['page']}{c['side']}")
